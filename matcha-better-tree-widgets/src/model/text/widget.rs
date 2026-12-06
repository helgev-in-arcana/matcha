//! Declarative [`TextVisual`] and leaf [`Text`] view with retained shaping/layout caching.
//!
//! Keeping text presentation orthogonal to clipping (`Clip` / `Surface::clip`) and keeping
//! [`Text`]'s `Measured` output strictly independent of `ellipsis` lets text compose cleanly
//! with `layout` containers without special-casing. Retained shaping and line-breaking caches
//! stay private inside `TextWidget` behind [`View::build`].

use std::sync::{Arc, Mutex};

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::{
    Children, Dirty, Draw, HitPolicy, LayoutEffect, MeasureChildren, MouseRay, PollEffect,
    PollInfo, View, Widget,
};

use crate::metrics::{
    sanitize_bounds, sanitize_limit, sanitize_measured, sanitize_non_negative,
};
use crate::model::color::{Color, sanitize_unit};
use crate::model::resources::has_positive_xy;
use crate::model::visual::{PaintSink, Visual};

use super::engine::{TextEngine, TextLayout};
use super::raster::build_text_paint;
use super::style::{
    FontFamily, FontStyle, FontWeight, LineHeight, TextAlign, TextContent, TextSpan, TextStyle,
    TextWrap,
};

/// Declarative, unclipped text [`Visual`] usable standalone via [`Text`] or composed inside
/// [`Surface`](crate::model::Surface) / [`Graphic`](crate::model::Graphic) / layered tuples.
///
/// By default text is **not clipped** to its assigned bounds; wrap with
/// [`Clip`](crate::model::Clip) or [`Surface::clip`](crate::model::Surface::clip) when
/// visual clipping is desired. Truncation with an ellipsis (`"…"`) is opted into explicitly
/// via [`Self::ellipsis`] and optional [`Self::max_lines`].
///
/// Note: registering new fonts on [`TextEngine`] after initial rendering automatically
/// invalidates retained [`Text`] leaf widgets; when embedding `TextVisual` directly inside
/// `Graphic` or `Surface`, register required fonts before first render or trigger a view update.
#[derive(Debug, Clone, PartialEq)]
pub struct TextVisual {
    content: TextContent,
    style: TextStyle,
    align: TextAlign,
    wrap: TextWrap,
    max_lines: Option<usize>,
    ellipsis: bool,
    opacity: f32,
}

impl TextVisual {
    /// Creates a plain-text `TextVisual` with default [`TextStyle`] (sans-serif 14px black),
    /// [`TextAlign::Start`], [`TextWrap::Wrap`], no line cap, no ellipsis, and opacity `1.0`.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self::from_content(TextContent::Plain(text.into()))
    }

    /// Creates a rich-text `TextVisual` composed from styled [`TextSpan`] segments.
    #[must_use]
    pub fn rich(spans: impl Into<Vec<TextSpan>>) -> Self {
        Self::from_content(TextContent::Rich(spans.into()))
    }

    #[must_use]
    fn from_content(content: TextContent) -> Self {
        Self {
            content,
            style: TextStyle::new(),
            align: TextAlign::Start,
            wrap: TextWrap::Wrap,
            max_lines: None,
            ellipsis: false,
            opacity: 1.0,
        }
    }

    /// Replaces the base [`TextStyle`].
    #[must_use]
    pub fn style(mut self, style: TextStyle) -> Self {
        self.style = style;
        self
    }

    /// Sets the primary [`FontFamily`] on the base style.
    #[must_use]
    pub fn font_family(mut self, family: FontFamily) -> Self {
        self.style = self.style.font_family(family);
        self
    }

    /// Appends a fallback [`FontFamily`] on the base style.
    #[must_use]
    pub fn fallback_family(mut self, family: FontFamily) -> Self {
        self.style = self.style.fallback_family(family);
        self
    }

    /// Sets the logical font size in pixels on the base style.
    #[must_use]
    pub fn font_size(mut self, size: f32) -> Self {
        self.style = self.style.font_size(size);
        self
    }

    /// Sets the [`FontWeight`] on the base style.
    #[must_use]
    pub fn font_weight(mut self, weight: FontWeight) -> Self {
        self.style = self.style.font_weight(weight);
        self
    }

    /// Sets the [`FontStyle`] on the base style.
    #[must_use]
    pub fn font_style(mut self, style: FontStyle) -> Self {
        self.style = self.style.font_style(style);
        self
    }

    /// Sets the foreground text [`Color`] on the base style.
    #[must_use]
    pub fn color(mut self, color: Color) -> Self {
        self.style = self.style.color(color);
        self
    }

    /// Sets the [`LineHeight`] on the base style.
    #[must_use]
    pub fn line_height(mut self, line_height: LineHeight) -> Self {
        self.style = self.style.line_height(line_height);
        self
    }

    /// Sets additional horizontal letter spacing in logical pixels on the base style.
    #[must_use]
    pub fn letter_spacing(mut self, spacing: f32) -> Self {
        self.style = self.style.letter_spacing(spacing);
        self
    }

    /// Enables or disables underline decoration on the base style.
    #[must_use]
    pub fn underline(mut self, underline: bool) -> Self {
        self.style = self.style.underline(underline);
        self
    }

    /// Enables or disables strikethrough decoration on the base style.
    #[must_use]
    pub fn strikethrough(mut self, strikethrough: bool) -> Self {
        self.style = self.style.strikethrough(strikethrough);
        self
    }

    /// Sets horizontal [`TextAlign`].
    #[must_use]
    pub const fn align(mut self, align: TextAlign) -> Self {
        self.align = align;
        self
    }

    /// Sets the [`TextWrap`] policy.
    #[must_use]
    pub const fn wrap(mut self, wrap: TextWrap) -> Self {
        self.wrap = wrap;
        self
    }

    /// Limits the number of displayed lines.
    #[must_use]
    pub const fn max_lines(mut self, max_lines: usize) -> Self {
        self.max_lines = Some(max_lines);
        self
    }

    /// Controls whether overflowing text is truncated with `"…"` on the last visible line.
    ///
    /// Does not affect [`Text`]'s `Measured` dimensions.
    #[must_use]
    pub const fn ellipsis(mut self, ellipsis: bool) -> Self {
        self.ellipsis = ellipsis;
        self
    }

    /// Sets the visual's opacity, sanitized to `[0.0, 1.0]`.
    #[must_use]
    pub fn opacity(mut self, opacity: f32) -> Self {
        self.opacity = sanitize_unit(opacity);
        self
    }

    /// Returns the base [`TextStyle`].
    #[must_use]
    pub fn text_style(&self) -> &TextStyle {
        &self.style
    }

    /// Returns the horizontal [`TextAlign`].
    #[must_use]
    pub const fn text_align(&self) -> TextAlign {
        self.align
    }

    /// Returns the [`TextWrap`] policy.
    #[must_use]
    pub const fn text_wrap(&self) -> TextWrap {
        self.wrap
    }

    /// Returns the configured maximum line count, if any.
    #[must_use]
    pub const fn max_line_count(&self) -> Option<usize> {
        self.max_lines
    }

    /// Returns `true` when ellipsis truncation is enabled.
    #[must_use]
    pub const fn has_ellipsis(&self) -> bool {
        self.ellipsis
    }

    /// Returns the sanitized opacity in `[0.0, 1.0]`.
    #[must_use]
    pub const fn opacity_value(&self) -> f32 {
        self.opacity
    }

    #[must_use]
    fn eq_except_opacity(&self, other: &Self) -> bool {
        self.content == other.content
            && self.style == other.style
            && self.align == other.align
            && self.wrap == other.wrap
            && self.max_lines == other.max_lines
            && self.ellipsis == other.ellipsis
    }

    #[must_use]
    fn same_layout_as(&self, other: &Self) -> bool {
        self.align == other.align
            && self.wrap == other.wrap
            && self.max_lines == other.max_lines
            && self.ellipsis == other.ellipsis
            && styles_same_layout(&self.style, &other.style)
            && content_same_layout(&self.content, &other.content)
    }
}

impl Visual for TextVisual {
    fn paint(&self, bounds: Bounds, ctx: &mut Context<'_>, sink: &mut PaintSink<'_>) {
        if !has_positive_xy(bounds)
            || self.opacity <= 0.0
            || self.content.is_empty()
            || self.max_lines == Some(0)
        {
            return;
        }

        let engine = ctx.get_or_init_resource(TextEngine::new);
        let layout = if self.ellipsis
            && let Some(ellipsized) = engine.shape_ellipsized(
                &self.content,
                &self.style,
                bounds.x,
                self.wrap,
                self.align,
                self.max_lines,
                Some(bounds.y),
            ) {
            ellipsized
        } else {
            let mut layout = engine.shape_content(&self.content, &self.style, self.wrap);
            // Always supply `bounds.x` so `TextAlign::Center` / `End` position `NoWrap` lines
            // inside `bounds.x` (soft wrapping is already disabled via `TextWrapMode::NoWrap`).
            layout.break_lines(Some(bounds.x), self.align, self.max_lines);
            layout
        };

        if let Some(paint) = build_text_paint(&layout, self.opacity, ctx) {
            sink.push(paint);
        }
    }
}

/// Zero-child leaf [`View`] rendering plain or rich text with retained shaping/layout caching.
///
/// Measurement is pure and independent of [`Self::ellipsis`]:
/// - [`TextWrap::NoWrap`] measures to the unbroken text's exact size.
/// - [`TextWrap::Wrap`] measures `min` (soft-wrapped minimum word/cluster width),
///   `preferred` (broken at `constraints.max_x()`), and `max` (unbroken content width).
///
/// `Text` uses [`HitPolicy::PASSTHROUGH`] and does not clip overflowing glyphs by default.
#[derive(Debug, Clone, PartialEq)]
pub struct Text {
    visual: TextVisual,
    key: Option<u64>,
    label: Option<String>,
}

impl Text {
    /// Creates a plain-text `Text` view with default typography.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self::from_visual(TextVisual::new(text))
    }

    /// Creates a rich-text `Text` view from styled [`TextSpan`] segments.
    #[must_use]
    pub fn rich(spans: impl Into<Vec<TextSpan>>) -> Self {
        Self::from_visual(TextVisual::rich(spans))
    }

    /// Wraps an existing [`TextVisual`] into a leaf `Text` view.
    #[must_use]
    pub fn from_visual(visual: TextVisual) -> Self {
        Self {
            visual,
            key: None,
            label: None,
        }
    }

    /// Replaces the base [`TextStyle`].
    #[must_use]
    pub fn style(mut self, style: TextStyle) -> Self {
        self.visual = self.visual.style(style);
        self
    }

    /// Sets the primary [`FontFamily`] on the base style.
    #[must_use]
    pub fn font_family(mut self, family: FontFamily) -> Self {
        self.visual = self.visual.font_family(family);
        self
    }

    /// Appends a fallback [`FontFamily`] on the base style.
    #[must_use]
    pub fn fallback_family(mut self, family: FontFamily) -> Self {
        self.visual = self.visual.fallback_family(family);
        self
    }

    /// Sets the logical font size in pixels on the base style.
    #[must_use]
    pub fn font_size(mut self, size: f32) -> Self {
        self.visual = self.visual.font_size(size);
        self
    }

    /// Sets the [`FontWeight`] on the base style.
    #[must_use]
    pub fn font_weight(mut self, weight: FontWeight) -> Self {
        self.visual = self.visual.font_weight(weight);
        self
    }

    /// Sets the [`FontStyle`] on the base style.
    #[must_use]
    pub fn font_style(mut self, style: FontStyle) -> Self {
        self.visual = self.visual.font_style(style);
        self
    }

    /// Sets the foreground text [`Color`] on the base style.
    #[must_use]
    pub fn color(mut self, color: Color) -> Self {
        self.visual = self.visual.color(color);
        self
    }

    /// Sets the [`LineHeight`] on the base style.
    #[must_use]
    pub fn line_height(mut self, line_height: LineHeight) -> Self {
        self.visual = self.visual.line_height(line_height);
        self
    }

    /// Sets additional horizontal letter spacing in logical pixels on the base style.
    #[must_use]
    pub fn letter_spacing(mut self, spacing: f32) -> Self {
        self.visual = self.visual.letter_spacing(spacing);
        self
    }

    /// Enables or disables underline decoration on the base style.
    #[must_use]
    pub fn underline(mut self, underline: bool) -> Self {
        self.visual = self.visual.underline(underline);
        self
    }

    /// Enables or disables strikethrough decoration on the base style.
    #[must_use]
    pub fn strikethrough(mut self, strikethrough: bool) -> Self {
        self.visual = self.visual.strikethrough(strikethrough);
        self
    }

    /// Sets horizontal [`TextAlign`].
    #[must_use]
    pub fn align(mut self, align: TextAlign) -> Self {
        self.visual = self.visual.align(align);
        self
    }

    /// Sets the [`TextWrap`] policy.
    #[must_use]
    pub fn wrap(mut self, wrap: TextWrap) -> Self {
        self.visual = self.visual.wrap(wrap);
        self
    }

    /// Limits the number of displayed lines.
    #[must_use]
    pub fn max_lines(mut self, max_lines: usize) -> Self {
        self.visual = self.visual.max_lines(max_lines);
        self
    }

    /// Controls whether overflowing text is truncated with `"…"` on the last visible line.
    #[must_use]
    pub fn ellipsis(mut self, ellipsis: bool) -> Self {
        self.visual = self.visual.ellipsis(ellipsis);
        self
    }

    /// Sets the text opacity, sanitized to `[0.0, 1.0]`.
    #[must_use]
    pub fn opacity(mut self, opacity: f32) -> Self {
        self.visual = self.visual.opacity(opacity);
        self
    }

    /// Assigns an explicit sibling reconciliation key.
    #[must_use]
    pub fn key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }

    /// Assigns a diagnostic label for this node.
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

impl View for Text {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        let initial_version = ctx
            .context()
            .resource::<TextEngine>()
            .map(|engine| engine.version());
        TextWidget {
            visual: self.visual.clone(),
            cache: Mutex::new(TextLayoutCache::with_version(initial_version)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LayoutKey {
    width_bits: u32,
    height_bits: u32,
}

impl LayoutKey {
    fn from_bounds(bounds: Bounds) -> Self {
        Self {
            width_bits: canonical_f32_bits(bounds.x),
            height_bits: canonical_f32_bits(bounds.y),
        }
    }
}

#[derive(Default)]
struct TextLayoutCache {
    /// Engine `(id, font_generation)` last acknowledged by tree invalidation (`poll`/`update`
    /// or initial `measure`). Kept separate from `shaped_version` so an intervening opacity
    /// redraw cannot hide a late font change from the next `poll`/`update` pass.
    notified_version: Option<(u64, u64)>,
    shaped_version: Option<(u64, u64)>,
    shaped: Option<TextLayout>,
    laid_out: Option<Arc<TextLayout>>,
    laid_out_version: Option<(u64, u64)>,
    last_layout_key: Option<LayoutKey>,
    cached_paint: Option<Option<matcha_better_tree::widget::Paint>>,
}

impl TextLayoutCache {
    fn with_version(initial_version: Option<(u64, u64)>) -> Self {
        Self {
            notified_version: initial_version,
            shaped_version: initial_version,
            shaped: None,
            laid_out: None,
            laid_out_version: None,
            last_layout_key: None,
            cached_paint: None,
        }
    }

    fn invalidate(&mut self) {
        self.shaped = None;
        self.laid_out = None;
        self.last_layout_key = None;
        self.cached_paint = None;
    }

    fn has_stale_version(&self, current: (u64, u64)) -> bool {
        let has_work = self.shaped.is_some()
            || self.laid_out.is_some()
            || self.laid_out_version.is_some();
        has_work && self.notified_version != Some(current)
    }

    fn sync_shaped_version(&mut self, current: (u64, u64)) {
        if self.shaped_version != Some(current) {
            self.shaped_version = Some(current);
            self.invalidate();
        }
    }

    fn ensure_shaped(&mut self, visual: &TextVisual, engine: &TextEngine) -> &mut TextLayout {
        let current = engine.version();
        self.sync_shaped_version(current);
        if self.notified_version.is_none() {
            self.notified_version = Some(current);
        }
        self.shaped
            .get_or_insert_with(|| engine.shape_content(&visual.content, &visual.style, visual.wrap))
    }

    /// Ensures `laid_out` matches `bounds` and `engine.version()`.
    ///
    /// Returns `(laid_out, version_changed)` where `version_changed` is `true`
    /// when a previously committed layout belonged to an older engine identity or generation.
    fn ensure_laid_out(
        &mut self,
        visual: &TextVisual,
        bounds: Bounds,
        engine: &TextEngine,
    ) -> (Option<Arc<TextLayout>>, bool) {
        let current = engine.version();
        self.sync_shaped_version(current);
        let version_changed = self
            .laid_out_version
            .is_some_and(|prev| prev != current);
        let key = LayoutKey::from_bounds(bounds);

        if self.last_layout_key == Some(key) && !version_changed {
            return (self.laid_out.clone(), false);
        }

        self.cached_paint = None;

        if !has_positive_xy(bounds) || visual.content.is_empty() || visual.max_lines == Some(0) {
            self.laid_out = None;
            self.laid_out_version = Some(current);
            self.last_layout_key = Some(key);
            return (None, version_changed);
        }

        let laid_out = if visual.ellipsis
            && let Some(ellipsized) = engine.shape_ellipsized(
                &visual.content,
                &visual.style,
                bounds.x,
                visual.wrap,
                visual.align,
                visual.max_lines,
                Some(bounds.y),
            ) {
            ellipsized
        } else {
            let mut layout = self.ensure_shaped(visual, engine).clone();
            // Always align within `bounds.x`; `TextWrap::NoWrap` already disabled soft breaks.
            layout.break_lines(Some(bounds.x), visual.align, visual.max_lines);
            layout
        };

        let shared = Arc::new(laid_out);
        self.laid_out = Some(Arc::clone(&shared));
        self.laid_out_version = Some(current);
        self.last_layout_key = Some(key);
        (Some(shared), version_changed)
    }
}

struct TextWidget {
    visual: TextVisual,
    cache: Mutex<TextLayoutCache>,
}

impl TextWidget {
    fn check_font_generation(&self, ctx: &Context<'_>) -> bool {
        let Some(engine) = ctx.resource::<TextEngine>() else {
            return false;
        };
        let current = engine.version();
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cache.has_stale_version(current) {
            cache.notified_version = Some(current);
            cache.sync_shaped_version(current);
            true
        } else {
            false
        }
    }
}

impl Widget for TextWidget {
    type V = Text;

    fn update(&mut self, view: &Self::V, ctx: &mut Context<'_>) -> Dirty {
        let font_changed = self.check_font_generation(ctx);
        if self.visual == view.visual {
            return if font_changed {
                Dirty::LAYOUT | Dirty::RENDER
            } else {
                Dirty::empty()
            };
        }

        if !font_changed && self.visual.eq_except_opacity(&view.visual) {
            self.visual = view.visual.clone();
            return Dirty::RENDER;
        }

        let layout_unchanged = !font_changed && self.visual.same_layout_as(&view.visual);
        self.visual = view.visual.clone();
        self.cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .invalidate();

        if layout_unchanged {
            Dirty::RENDER
        } else {
            Dirty::LAYOUT | Dirty::RENDER
        }
    }

    fn poll(&mut self, info: PollInfo, ctx: &mut Context<'_>) -> PollEffect {
        let font_changed = self.check_font_generation(ctx);
        match info.phase.default_effect() {
            PollEffect::Keep { dirty, next_poll } => PollEffect::Keep {
                dirty: if font_changed {
                    dirty | Dirty::LAYOUT | Dirty::RENDER
                } else {
                    dirty
                },
                next_poll,
            },
            PollEffect::Enter { dirty, next_poll } => PollEffect::Enter {
                dirty: if font_changed {
                    dirty | Dirty::LAYOUT | Dirty::RENDER
                } else {
                    dirty
                },
                next_poll,
            },
            PollEffect::FinishExit => PollEffect::FinishExit,
        }
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::PASSTHROUGH
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> bool {
        self.visual.hit_test(bounds, ray, ctx)
    }

    fn measure(
        &self,
        constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        if self.visual.content.is_empty() || self.visual.max_lines == Some(0) {
            return Measured::exact(Bounds::xy(0.0, 0.0));
        }

        let engine = ctx.get_or_init_resource(TextEngine::new);
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let shaped = cache.ensure_shaped(&self.visual, &engine);

        match self.visual.wrap {
            TextWrap::NoWrap => {
                shaped.break_lines(None, self.visual.align, self.visual.max_lines);
                let [w, h] = shaped.size();
                Measured::exact(sanitize_bounds(Bounds::xy(w, h)))
            }
            TextWrap::Wrap => {
                let max_x = sanitize_limit(constraints.max_x());
                let hint_w = max_x.is_finite().then_some(max_x);
                shaped.break_lines(hint_w, self.visual.align, self.visual.max_lines);
                let [raw_w, raw_h] = shaped.size();
                let pref_w = sanitize_non_negative(raw_w);
                let pref_h = sanitize_non_negative(raw_h);
                let cw = shaped.content_widths();
                let min_x = sanitize_non_negative(cw.min).min(pref_w);
                let max_x = sanitize_non_negative(cw.max).max(pref_w);
                sanitize_measured(
                    Bounds::xy(min_x, pref_h),
                    Bounds::xy(pref_w, pref_h),
                    Bounds::xy(max_x, pref_h),
                )
            }
        }
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        _children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let engine = ctx.get_or_init_resource(TextEngine::new);
        let (_, font_gen_changed) = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ensure_laid_out(&self.visual, bounds, &engine);

        if font_gen_changed {
            LayoutEffect::RenderChanged
        } else {
            LayoutEffect::Unchanged
        }
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        let opacity = self.visual.opacity_value();
        if !has_positive_xy(bounds)
            || opacity <= 0.0
            || self.visual.content.is_empty()
            || self.visual.max_lines == Some(0)
        {
            return draw;
        }

        let engine = ctx.get_or_init_resource(TextEngine::new);
        let (layout, cached_paint) = {
            let mut cache = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let (layout, _) = cache.ensure_laid_out(&self.visual, bounds, &engine);
            (layout, cache.cached_paint.clone())
        };

        if let Some(cached) = cached_paint {
            if let Some(mut paint) = cached {
                paint.opacity = opacity;
                draw.color.push(paint);
            }
            return draw;
        }

        let built = layout
            .as_deref()
            .and_then(|layout| build_text_paint(layout, 1.0, ctx));
        {
            let mut cache = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if cache.last_layout_key == Some(LayoutKey::from_bounds(bounds)) {
                cache.cached_paint = Some(built.clone());
            }
        }
        if let Some(mut paint) = built {
            paint.opacity = opacity;
            draw.color.push(paint);
        }
        draw
    }
}

#[inline]
fn canonical_f32_bits(value: f32) -> u32 {
    if value == 0.0 {
        0.0_f32.to_bits()
    } else if value.is_nan() {
        f32::NAN.to_bits()
    } else {
        value.to_bits()
    }
}

fn styles_same_layout(a: &TextStyle, b: &TextStyle) -> bool {
    a.family() == b.family()
        && a.fallback_families() == b.fallback_families()
        && a.size() == b.size()
        && a.weight() == b.weight()
        && a.style() == b.style()
        && a.height() == b.height()
        && a.spacing() == b.spacing()
        && a.has_underline() == b.has_underline()
        && a.has_strikethrough() == b.has_strikethrough()
}

fn content_same_layout(a: &TextContent, b: &TextContent) -> bool {
    match (a, b) {
        (TextContent::Plain(lhs), TextContent::Plain(rhs)) => lhs == rhs,
        (TextContent::Rich(lhs), TextContent::Rich(rhs)) => {
            lhs.len() == rhs.len()
                && lhs.iter().zip(rhs.iter()).all(|(sa, sb)| {
                    sa.text() == sb.text()
                        && sa.family() == sb.family()
                        && sa.size() == sb.size()
                        && sa.weight() == sb.weight()
                        && sa.style() == sb.style()
                        && sa.height() == sb.height()
                        && sa.spacing() == sb.spacing()
                        && sa.has_underline() == sb.has_underline()
                        && sa.has_strikethrough() == sb.has_strikethrough()
                })
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::marker::PhantomData;
    use std::path::Path;

    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::metrics::Position;
    use matcha_better_tree::pass::{layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::tree::reconcile::DeclContext;
    use nalgebra::Matrix4;

    use super::super::engine::GenericFamily;

    fn test_services() -> Services {
        let font_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../matcha-web/src/assets/NotoSansJP-VF.ttf");
        let engine = if let Ok(bytes) = std::fs::read(&font_path) {
            let engine = TextEngine::empty();
            let count = engine.register_font_bytes(bytes);
            assert!(count > 0);
            assert!(engine.set_generic_family(GenericFamily::SansSerif, "Noto Sans JP"));
            engine
        } else {
            TextEngine::new()
        };

        let mut services = Services::new();
        services.insert_resource(engine);
        services
    }

    struct MeasureDriver<V: View> {
        constraints: Constraints,
        recorded: Arc<Mutex<Vec<Measured>>>,
        child: V,
    }

    impl<V: View> View for MeasureDriver<V> {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            MeasureDriverWidget::<V> {
                constraints: self.constraints,
                recorded: Arc::clone(&self.recorded),
                _marker: PhantomData,
            }
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            children.child(&self.child);
        }
    }

    struct MeasureDriverWidget<V: View> {
        constraints: Constraints,
        recorded: Arc<Mutex<Vec<Measured>>>,
        _marker: PhantomData<fn() -> V>,
    }

    impl<V: View> Widget for MeasureDriverWidget<V> {
        type V = MeasureDriver<V>;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            self.constraints = view.constraints;
            Dirty::LAYOUT
        }

        fn measure(
            &self,
            _: Constraints,
            mut children: MeasureChildren<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> Measured {
            let mut out = Measured::default();
            children.for_each(|_, mut child| {
                out = child.measure(self.constraints, ctx);
            });
            out
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            mut children: Children<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            children.for_each(|_, mut child| {
                let m = child.measure(self.constraints, ctx);
                self.recorded.lock().expect("recorded lock").push(m);
                child.layout(
                    Position {
                        bounds,
                        affine: Matrix4::identity(),
                    },
                    ctx,
                );
            });
            LayoutEffect::Unchanged
        }

        fn render(&self, _: Bounds, _: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    fn measure_text(view: Text, constraints: Constraints) -> Measured {
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let driver = MeasureDriver {
            constraints,
            recorded: Arc::clone(&recorded),
            child: view,
        };
        let env = FrameEnv::default();
        let mut services = test_services();
        let mut tree = Tree::new();
        tree.update(&driver, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 200.0), env, &mut services);
        let guard = recorded.lock().expect("recorded lock");
        *guard.last().expect("measure must be recorded")
    }

    #[test]
    fn text_visual_and_view_builders_metadata_and_defaults() {
        let visual = TextVisual::new("Hello")
            .font_size(18.0)
            .font_weight(FontWeight::BOLD)
            .font_style(FontStyle::Italic)
            .color(Color::WHITE)
            .align(TextAlign::Center)
            .wrap(TextWrap::NoWrap)
            .max_lines(2)
            .ellipsis(true)
            .opacity(0.6);

        assert_eq!(visual.text_style().size(), 18.0);
        assert_eq!(visual.text_style().weight(), FontWeight::BOLD);
        assert_eq!(visual.text_style().style(), FontStyle::Italic);
        assert_eq!(visual.text_style().text_color(), Color::WHITE);
        assert_eq!(visual.text_align(), TextAlign::Center);
        assert_eq!(visual.text_wrap(), TextWrap::NoWrap);
        assert_eq!(visual.max_line_count(), Some(2));
        assert!(visual.has_ellipsis());
        assert_eq!(visual.opacity_value(), 0.6);

        let view = Text::from_visual(visual).key(99).label("greeting");
        assert_eq!(View::key(&view), Some(99));
        assert_eq!(View::label(&view), Some("greeting"));
    }

    #[test]
    fn pure_measured_contract_is_independent_of_ellipsis() {
        let sample = "Hello world from Matcha text widget";
        let constraints = Constraints::new([0.0, 120.0], [0.0, Constraints::UNBOUNDED], [0.0, 0.0]);

        // NoWrap: exact width regardless of ellipsis.
        let nowrap_plain = measure_text(
            Text::new(sample).font_size(16.0).wrap(TextWrap::NoWrap).ellipsis(false),
            constraints,
        );
        let nowrap_ellipsis = measure_text(
            Text::new(sample).font_size(16.0).wrap(TextWrap::NoWrap).ellipsis(true),
            constraints,
        );
        assert_eq!(nowrap_plain, nowrap_ellipsis);
        assert_eq!(nowrap_plain.min, nowrap_plain.preferred);
        assert_eq!(nowrap_plain.preferred, nowrap_plain.max);
        assert!(nowrap_plain.preferred.x > 120.0);

        // Wrap: min <= preferred <= max regardless of ellipsis.
        let wrap_plain = measure_text(
            Text::new(sample).font_size(16.0).wrap(TextWrap::Wrap).ellipsis(false),
            constraints,
        );
        let wrap_ellipsis = measure_text(
            Text::new(sample).font_size(16.0).wrap(TextWrap::Wrap).ellipsis(true),
            constraints,
        );
        assert_eq!(wrap_plain, wrap_ellipsis);
        assert!(wrap_plain.min.x <= wrap_plain.preferred.x);
        assert!(wrap_plain.preferred.x <= wrap_plain.max.x);
        assert!(wrap_plain.preferred.y > nowrap_plain.preferred.y);
    }

    #[test]
    fn text_widget_update_returns_expected_dirty_flags() {
        let mut services = test_services();
        let env = FrameEnv::default();
        let mut tree = Tree::new();

        let base = Text::new("Hello").font_size(16.0).color(Color::BLACK);
        tree.update(&base, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 50.0), env, &mut services);
        let scene_1 = render::render(&mut tree, env, &mut services).expect("render 1");
        assert_eq!(scene_1.phases[0].objects.len(), 1);
        assert!(scene_1.pixel_masks.is_empty());

        // Opacity-only update keeps layout valid and renders with new opacity.
        let faded = base.clone().opacity(0.4);
        tree.update(&faded, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let scene_2 = render::render(&mut tree, env, &mut services).expect("render 2");
        assert_eq!(scene_2.phases[0].objects.len(), 1);
        assert_eq!(scene_2.phases[0].objects[0].opacity, 0.4);

        // Color-only update re-renders cleanly without requiring a layout pass.
        let red = faded.color(Color::rgb(1.0, 0.0, 0.0));
        tree.update(&red, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let scene_3 = render::render(&mut tree, env, &mut services).expect("render 3");
        assert_eq!(scene_3.phases[0].objects.len(), 1);
        assert_ne!(
            scene_3.phases[0].objects[0].texture,
            scene_2.phases[0].objects[0].texture
        );
    }

    #[test]
    fn empty_whitespace_zero_opacity_and_zero_bounds_emit_empty_scene() {
        let env = FrameEnv::default();
        let cases = [
            (Text::new(""), Bounds::xy(100.0, 40.0)),
            (Text::new("    "), Bounds::xy(100.0, 40.0)),
            (Text::new("Hello").opacity(0.0), Bounds::xy(100.0, 40.0)),
            (Text::new("Hello").max_lines(0), Bounds::xy(100.0, 40.0)),
            (Text::new("Hello"), Bounds::xy(0.0, 40.0)),
            (Text::new("Hello"), Bounds::xy(100.0, 0.0)),
        ];

        for (view, bounds) in cases {
            let mut services = test_services();
            let mut tree = Tree::new();
            tree.update(&view, env, &mut services);
            let _ = poll::poll(&mut tree, env, &mut services);
            layout::layout(&mut tree, bounds, env, &mut services);
            let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");
            let total_objects: usize = scene.phases.iter().map(|p| p.objects.len()).sum();
            assert_eq!(total_objects, 0);
            assert!(scene.pixel_masks.is_empty());
        }
    }

    #[test]
    fn rich_text_and_ellipsis_render_single_unclipped_paint() {
        let env = FrameEnv::default();
        let mut services = test_services();
        let mut tree = Tree::new();

        let view = Text::rich(vec![
            TextSpan::new("こんにちは").color(Color::rgb(0.9, 0.1, 0.1)),
            TextSpan::new("世界！これは長いテキストです。")
                .color(Color::rgb(0.1, 0.2, 0.9))
                .underline(true),
        ])
        .font_size(16.0)
        .max_lines(1)
        .ellipsis(true);

        tree.update(&view, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(110.0, 40.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");
        assert_eq!(scene.phases[0].objects.len(), 1);
        assert!(
            scene.pixel_masks.is_empty(),
            "Text must not clip by default"
        );
    }

    #[test]
    fn text_widget_dirty_flags_and_hit_policy_match_contract() {
        struct UpdateProbe;
        struct UpdateProbeWidget;

        impl View for UpdateProbe {
            type ChildData = ();

            fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
                let ctx = ctx.context();
                let base = Text::new("Hello").font_size(16.0).color(Color::BLACK);
                let mut widget = TextWidget {
                    visual: base.visual.clone(),
                    cache: Mutex::new(TextLayoutCache::default()),
                };
                assert_eq!(widget.hit_policy(), HitPolicy::PASSTHROUGH);
                assert_eq!(widget.update(&base, ctx), Dirty::empty());

                let opacity_only = base.clone().opacity(0.5);
                assert_eq!(widget.update(&opacity_only, ctx), Dirty::RENDER);

                let color_only = opacity_only.clone().color(Color::rgb(1.0, 0.0, 0.0));
                assert_eq!(widget.update(&color_only, ctx), Dirty::RENDER);

                let size_changed = color_only.clone().font_size(24.0);
                assert_eq!(
                    widget.update(&size_changed, ctx),
                    Dirty::LAYOUT | Dirty::RENDER
                );

                let align_changed = size_changed.clone().align(TextAlign::End);
                assert_eq!(
                    widget.update(&align_changed, ctx),
                    Dirty::LAYOUT | Dirty::RENDER
                );

                let ellipsis_changed = align_changed.clone().ellipsis(true);
                assert_eq!(
                    widget.update(&ellipsis_changed, ctx),
                    Dirty::LAYOUT | Dirty::RENDER
                );

                UpdateProbeWidget
            }
        }

        impl Widget for UpdateProbeWidget {
            type V = UpdateProbe;

            fn update(&mut self, _: &Self::V, _: &mut Context<'_>) -> Dirty {
                Dirty::empty()
            }

            fn measure(&self, _: Constraints, _: MeasureChildren<'_, ()>, _: &mut Context<'_>) -> Measured {
                Measured::default()
            }

            fn layout(&mut self, _: Bounds, _: Children<'_, ()>, _: &mut Context<'_>) -> LayoutEffect {
                LayoutEffect::Unchanged
            }

            fn render(&self, _: Bounds, _: &mut Context<'_>) -> Draw {
                Draw::default()
            }
        }

        let mut services = test_services();
        let mut tree = Tree::new();
        tree.update(&UpdateProbe, FrameEnv::default(), &mut services);
    }
}
