//! Thread-safe Parley shaping engine, font registry, and editing layout primitives.
//!
//! Isolating Parley's font database (`FontContext`) and shaping scratch space (`LayoutContext`)
//! inside [`TextEngine`] keeps text measurement and hit-testing pure and renderer-agnostic while
//! sharing font discovery across the widget tree. A monotonically increasing font generation
//! counter lets widgets invalidate cached layouts when new fonts are registered, and
//! [`TextEngine::empty`] avoids OS font scanning so `wasm32` targets and unit tests remain
//! deterministic.
//!
//! [`TextLayout`] exposes both line-breaking metrics for static text widgets and cluster-accurate
//! cursor/selection geometry for interactive text editing.

use std::borrow::Cow;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::metrics::{sanitize_finite, sanitize_non_negative};
use crate::model::resources::next_visual_id;

use super::style::{FontFamily, TextAlign, TextBrush, TextContent, TextSpan, TextStyle, TextWrap};

/// Tolerance in logical pixels used when comparing floating-point line widths and heights
/// during ellipsis fitting.
const FIT_EPSILON: f32 = 1e-3;

/// Standard generic font family slots that can be mapped to a registered family name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GenericFamily {
    /// Generic sans-serif fallback family (`sans-serif`).
    SansSerif,
    /// Generic serif fallback family (`serif`).
    Serif,
    /// Generic fixed-width fallback family (`monospace`).
    Monospace,
    /// Platform default user-interface family (`system-ui`).
    SystemUi,
}

impl GenericFamily {
    /// Converts this generic family slot into Fontique's [`parley::fontique::GenericFamily`].
    #[inline]
    #[must_use]
    pub(crate) const fn to_fontique(self) -> parley::fontique::GenericFamily {
        match self {
            Self::SansSerif => parley::fontique::GenericFamily::SansSerif,
            Self::Serif => parley::fontique::GenericFamily::Serif,
            Self::Monospace => parley::fontique::GenericFamily::Monospace,
            Self::SystemUi => parley::fontique::GenericFamily::SystemUi,
        }
    }
}

/// Intrinsic minimum and maximum horizontal widths of a shaped [`TextLayout`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ContentWidths {
    /// Narrowest width achievable when every soft line-break opportunity is taken.
    pub min: f32,
    /// Widest width required when no soft line-break opportunities are taken.
    pub max: f32,
}

/// Axis-aligned rectangle in layout-local logical coordinates (top-left origin).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TextRect {
    /// Left coordinate in logical pixels.
    pub x: f32,
    /// Top coordinate in logical pixels.
    pub y: f32,
    /// Non-negative rectangle width in logical pixels.
    pub width: f32,
    /// Non-negative rectangle height in logical pixels.
    pub height: f32,
}

/// Direction from which a [`TextCursor`] attaches to a cluster boundary.
///
/// At soft-wrapped line boundaries, the same UTF-8 byte index visually sits either at the
/// end of the preceding line ([`TextAffinity::Upstream`]) or at the start of the following
/// line ([`TextAffinity::Downstream`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum TextAffinity {
    /// Attached to the character logically following the cursor byte index.
    #[default]
    Downstream,
    /// Attached to the character logically preceding the cursor byte index.
    Upstream,
}

impl TextAffinity {
    /// Converts this affinity into Parley's [`parley::Affinity`].
    #[inline]
    #[must_use]
    pub(crate) const fn to_parley(self) -> parley::Affinity {
        match self {
            Self::Downstream => parley::Affinity::Downstream,
            Self::Upstream => parley::Affinity::Upstream,
        }
    }

    /// Converts Parley's [`parley::Affinity`] into [`TextAffinity`].
    #[inline]
    #[must_use]
    pub(crate) const fn from_parley(affinity: parley::Affinity) -> Self {
        match affinity {
            parley::Affinity::Downstream => Self::Downstream,
            parley::Affinity::Upstream => Self::Upstream,
        }
    }
}

/// Logical UTF-8 byte position and visual line-wrap affinity within a [`TextLayout`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct TextCursor {
    index: usize,
    affinity: TextAffinity,
}

impl TextCursor {
    /// Creates a cursor at the given UTF-8 byte `index` with visual `affinity`.
    #[must_use]
    pub const fn new(index: usize, affinity: TextAffinity) -> Self {
        Self { index, affinity }
    }

    /// Returns the UTF-8 byte index in the source text.
    #[must_use]
    pub const fn index(self) -> usize {
        self.index
    }

    /// Returns the visual attachment affinity at soft-wrap boundaries.
    #[must_use]
    pub const fn affinity(self) -> TextAffinity {
        self.affinity
    }
}

/// Internal synchronized state owned by [`TextEngine`].
struct TextEngineInner {
    font_cx: parley::FontContext,
    layout_cx: parley::LayoutContext<TextBrush>,
    font_generation: u64,
}

/// Maps byte offsets between original text containing CRLF (`\r\n`) and normalized LF (`\n`) text
/// passed into Parley so Windows line endings count as a single hard break without shifting caller
/// byte indices.
#[derive(Debug, Clone, Default)]
struct CrlfMap {
    /// Original byte offsets of each stripped `\r` (strictly increasing).
    orig_cr_positions: Vec<usize>,
    /// Normalized byte offsets of each `\n` that originated from `\r\n` (strictly increasing).
    norm_lf_positions: Vec<usize>,
}

impl CrlfMap {
    fn normalize(text: &str) -> (Cow<'_, str>, Self) {
        if !text.as_bytes().windows(2).any(|w| w == b"\r\n") {
            return (Cow::Borrowed(text), Self::default());
        }
        let bytes = text.as_bytes();
        let mut out = String::with_capacity(text.len());
        let mut orig_cr_positions = Vec::new();
        let mut norm_lf_positions = Vec::new();
        let mut i = 0usize;
        let mut chunk_start = 0usize;
        while i + 1 < bytes.len() {
            if bytes[i] == b'\r' && bytes[i + 1] == b'\n' {
                out.push_str(&text[chunk_start..i]);
                orig_cr_positions.push(i);
                norm_lf_positions.push(out.len());
                out.push('\n');
                i += 2;
                chunk_start = i;
            } else {
                i += 1;
            }
        }
        out.push_str(&text[chunk_start..]);
        (
            Cow::Owned(out),
            Self {
                orig_cr_positions,
                norm_lf_positions,
            },
        )
    }

    #[inline]
    fn orig_to_norm(&self, orig_idx: usize) -> usize {
        if self.orig_cr_positions.is_empty() {
            return orig_idx;
        }
        let stripped_before = self.orig_cr_positions.partition_point(|&cr| cr < orig_idx);
        orig_idx.saturating_sub(stripped_before)
    }

    #[inline]
    fn norm_to_orig(&self, norm_idx: usize) -> usize {
        if self.norm_lf_positions.is_empty() {
            return norm_idx;
        }
        let added_before = self.norm_lf_positions.partition_point(|&lf| lf < norm_idx);
        norm_idx.saturating_add(added_before)
    }
}

/// Thread-safe shared font registry and text shaping engine.
///
/// Store one `TextEngine` in widget services (via `Context::get_or_init_resource(TextEngine::new)`
/// or `ui.resources_mut().insert_resource(engine)`) so font discovery and Parley scratch buffers are reused
/// across all text widgets.
pub struct TextEngine {
    id: u64,
    inner: Mutex<TextEngineInner>,
}

impl Default for TextEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for TextEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextEngine")
            .field("font_generation", &self.font_generation())
            .finish_non_exhaustive()
    }
}

impl TextEngine {
    /// Creates a text engine backed by Parley's default system font discovery.
    #[must_use]
    pub fn new() -> Self {
        Self::from_font_context(parley::FontContext::new())
    }

    /// Creates a text engine with an empty font collection and no OS font scanning.
    ///
    /// Use this on `wasm32` targets or in deterministic unit tests where fonts are explicitly
    /// registered via [`Self::register_font_bytes`].
    #[must_use]
    pub fn empty() -> Self {
        let collection = parley::fontique::Collection::new(parley::fontique::CollectionOptions {
            shared: false,
            system_fonts: false,
        });
        let font_cx = parley::FontContext {
            collection,
            source_cache: parley::fontique::SourceCache::default(),
        };
        Self::from_font_context(font_cx)
    }

    /// Wraps a configured [`parley::FontContext`] in a synchronized [`TextEngine`].
    #[must_use]
    fn from_font_context(font_cx: parley::FontContext) -> Self {
        Self {
            id: next_visual_id(),
            inner: Mutex::new(TextEngineInner {
                font_cx,
                layout_cx: parley::LayoutContext::new(),
                font_generation: 0,
            }),
        }
    }

    /// Locks the internal engine state, recovering cleanly if a previous thread panicked.
    #[inline]
    fn lock_inner(&self) -> MutexGuard<'_, TextEngineInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Registers one or more font faces from raw OpenType/TrueType font bytes.
    ///
    /// Returns the number of registered faces and increments [`Self::font_generation`] when
    /// at least one face is registered.
    pub fn register_font_bytes(&self, bytes: impl Into<Arc<[u8]>>) -> usize {
        let arc: Arc<[u8]> = bytes.into();
        let data: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(arc);
        let blob = parley::fontique::Blob::new(data);
        let mut inner = self.lock_inner();
        let families = inner.font_cx.collection.register_fonts(blob, None);
        let face_count: usize = families.iter().map(|(_, infos)| infos.len()).sum();
        if face_count > 0 {
            inner.font_generation = inner.font_generation.wrapping_add(1);
        }
        face_count
    }

    /// Maps a [`GenericFamily`] slot to a registered font family name.
    ///
    /// Returns `true` and increments [`Self::font_generation`] if `family_name` exists in the
    /// collection; otherwise leaves the mapping unchanged and returns `false`.
    pub fn set_generic_family(&self, generic: GenericFamily, family_name: &str) -> bool {
        let mut inner = self.lock_inner();
        let Some(family_id) = inner.font_cx.collection.family_id(family_name) else {
            return false;
        };
        inner
            .font_cx
            .collection
            .set_generic_families(generic.to_fontique(), std::iter::once(family_id));
        inner.font_generation = inner.font_generation.wrapping_add(1);
        true
    }

    /// Returns the monotonically increasing font generation counter.
    ///
    /// Widgets compare this value against their cached generation to detect newly registered
    /// fonts or updated generic-family mappings.
    #[must_use]
    pub fn font_generation(&self) -> u64 {
        self.lock_inner().font_generation
    }

    /// Returns `(engine_id, font_generation)` so widget caches invalidate both when fonts are
    /// registered and when the `TextEngine` resource itself is replaced.
    #[must_use]
    pub(crate) fn version(&self) -> (u64, u64) {
        (self.id, self.font_generation())
    }

    /// Shapes plain UTF-8 text with a single base [`TextStyle`].
    ///
    /// Call [`TextLayout::break_lines`] on the returned layout before querying visual line
    /// sizes, caret rectangles, or selection geometry.
    #[must_use]
    pub fn shape_plain(&self, text: &str, style: &TextStyle) -> TextLayout {
        self.shape_plain_with_wrap(text, style, TextWrap::Wrap)
    }

    pub(crate) fn shape_plain_with_wrap(
        &self,
        text: &str,
        style: &TextStyle,
        wrap: TextWrap,
    ) -> TextLayout {
        let mut inner = self.lock_inner();
        let (layout, crlf_map) = shape_text_locked(&mut inner, text, None, style, wrap);
        TextLayout::from_parley(layout, crlf_map, style_has_decorations(style, None))
    }

    /// Shapes a sequence of rich [`TextSpan`] segments inheriting unset properties from `base_style`.
    ///
    /// Call [`TextLayout::break_lines`] on the returned layout before querying visual line
    /// sizes, caret rectangles, or selection geometry.
    #[must_use]
    pub fn shape_rich(&self, spans: &[TextSpan], base_style: &TextStyle) -> TextLayout {
        let full_text = concat_span_text(spans);
        let mut inner = self.lock_inner();
        let (layout, crlf_map) = shape_text_locked(
            &mut inner,
            full_text.as_ref(),
            Some(spans),
            base_style,
            TextWrap::Wrap,
        );
        TextLayout::from_parley(
            layout,
            crlf_map,
            style_has_decorations(base_style, Some(spans)),
        )
    }

    /// Shapes internal plain or rich [`TextContent`] using `base_style` and `wrap`.
    #[must_use]
    pub(crate) fn shape_content(
        &self,
        content: &TextContent,
        base_style: &TextStyle,
        wrap: TextWrap,
    ) -> TextLayout {
        let mut inner = self.lock_inner();
        let (layout, crlf_map, decorated) = shape_content_locked(&mut inner, content, base_style, wrap);
        TextLayout::from_parley(layout, crlf_map, decorated)
    }

    /// Builds an ellipsized [`TextLayout`] appending `"…"` when `content` overflows `max_width`,
    /// `max_lines`, or `max_height`.
    ///
    /// Returns `None` when the unbroken/wrapped text already fits within every supplied limit so
    /// callers can reuse their existing layout without extra allocations.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn shape_ellipsized(
        &self,
        content: &TextContent,
        base_style: &TextStyle,
        max_width: f32,
        wrap: TextWrap,
        align: TextAlign,
        max_lines: Option<usize>,
        max_height: Option<f32>,
    ) -> Option<TextLayout> {
        if content.is_empty() {
            return None;
        }

        let finite_max_width = max_width
            .is_finite()
            .then_some(sanitize_non_negative(max_width));
        let break_width = finite_max_width;

        let mut inner = self.lock_inner();
        let (mut original, original_crlf, decorated) =
            shape_content_locked(&mut inner, content, base_style, wrap);
        original.break_all_lines(break_width);
        if original.is_empty() {
            return None;
        }

        let mut limit = original.len();
        if let Some(ml) = max_lines {
            limit = limit.min(ml);
        }
        if let Some(mh) = max_height.filter(|h| h.is_finite()) {
            let height_limit = if mh <= 0.0 {
                0
            } else {
                let mut acc_h = 0.0_f32;
                let mut fitting = 0usize;
                for line in original.lines() {
                    acc_h += sanitize_non_negative(line.metrics().line_height);
                    if acc_h <= mh + FIT_EPSILON {
                        fitting += 1;
                    } else {
                        break;
                    }
                }
                fitting.max(1)
            };
            limit = limit.min(height_limit);
        }

        if limit == 0 {
            return Some(TextLayout {
                layout: parley::Layout::new(),
                crlf_map: CrlfMap::default(),
                intrinsic_widths: ContentWidths::default(),
                include_trailing_whitespace: decorated,
                broken_max_width: break_width,
                aligned: align,
                visible_lines: Some(0),
            });
        }

        let exceeds_lines = original.len() > limit;
        let exceeds_width = finite_max_width.is_some_and(|mw| {
            original
                .lines()
                .take(limit)
                .any(|line| line_extent_width(line.metrics(), decorated) > mw + FIT_EPSILON)
        });
        if !exceeds_lines && !exceeds_width {
            return None;
        }

        let full_text = content.full_text();
        let raw_norm_end = original
            .get(limit - 1)
            .map_or(full_text.len(), |line| line.text_range().end);
        let raw_end = original_crlf
            .norm_to_orig(raw_norm_end)
            .min(full_text.len());
        let mut end = raw_end;
        while end > 0 && !full_text.is_char_boundary(end) {
            end -= 1;
        }
        // Strip only the single line terminator belonging to the final retained line,
        // preserving intentional preceding blank lines (e.g. `A\n\nB` with `max_lines(2)`).
        let prefix = strip_single_trailing_newline(&full_text[..end]);

        let mut boundaries: Vec<usize> = prefix.char_indices().map(|(i, _)| i).collect();
        boundaries.push(prefix.len());

        let mut lo = 0usize;
        let mut hi = boundaries.len();
        let mut best: Option<(parley::Layout<TextBrush>, CrlfMap)> = None;

        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let cut = boundaries[mid];
            let candidate_content = content.slice_prefix_with_ellipsis(cut);
            let (mut candidate, candidate_crlf, _) =
                shape_content_locked(&mut inner, &candidate_content, base_style, wrap);
            candidate.break_all_lines(break_width);

            let within_lines = candidate.len() <= limit;
            let within_width = finite_max_width.is_none_or(|mw| {
                candidate
                    .lines()
                    .take(limit)
                    .all(|line| line_extent_width(line.metrics(), decorated) <= mw + FIT_EPSILON)
            });

            if within_lines && within_width {
                best = Some((candidate, candidate_crlf));
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        let (mut chosen, chosen_crlf) = match best {
            Some(pair) => pair,
            None => {
                // Even a bare ellipsis exceeds the narrow width; degrade gracefully to "…".
                let fallback_content = content.slice_prefix_with_ellipsis(0);
                let (mut fallback, fallback_crlf, _) =
                    shape_content_locked(&mut inner, &fallback_content, base_style, wrap);
                fallback.break_all_lines(break_width);
                (fallback, fallback_crlf)
            }
        };

        let intrinsic_widths = compute_content_widths(&chosen);
        chosen.align(align.to_parley(), parley::AlignmentOptions::default());

        Some(TextLayout {
            layout: chosen,
            crlf_map: chosen_crlf,
            intrinsic_widths,
            include_trailing_whitespace: decorated,
            broken_max_width: break_width,
            aligned: align,
            visible_lines: Some(limit),
        })
    }
}

/// Shaped and optionally line-broken text layout supporting measurement, rendering, and editing.
#[derive(Clone)]
pub struct TextLayout {
    layout: parley::Layout<TextBrush>,
    crlf_map: CrlfMap,
    intrinsic_widths: ContentWidths,
    include_trailing_whitespace: bool,
    broken_max_width: Option<f32>,
    aligned: TextAlign,
    visible_lines: Option<usize>,
}

impl fmt::Debug for TextLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextLayout")
            .field("broken_max_width", &self.broken_max_width)
            .field("aligned", &self.aligned)
            .field("visible_lines", &self.visible_lines)
            .field("line_count", &self.line_count())
            .field("size", &self.size())
            .finish_non_exhaustive()
    }
}

impl TextLayout {
    /// Wraps a newly shaped Parley layout prior to line breaking.
    #[must_use]
    fn from_parley(
        layout: parley::Layout<TextBrush>,
        crlf_map: CrlfMap,
        include_trailing_whitespace: bool,
    ) -> Self {
        let intrinsic_widths = compute_content_widths(&layout);
        Self {
            layout,
            crlf_map,
            intrinsic_widths,
            include_trailing_whitespace,
            broken_max_width: None,
            aligned: TextAlign::Start,
            visible_lines: None,
        }
    }

    /// Returns intrinsic minimum and maximum horizontal widths of the shaped text.
    ///
    /// Cached from unaligned shaping so `TextAlign::Justify` never mutates intrinsic widths.
    #[must_use]
    pub fn content_widths(&self) -> ContentWidths {
        self.intrinsic_widths
    }

    /// Breaks lines within optional `max_width`, aligns them, and records `max_lines`.
    ///
    /// Non-finite `max_width` values are treated as unbounded (`None`); negative finite values
    /// clamp to `0.0`.
    pub fn break_lines(
        &mut self,
        max_width: Option<f32>,
        align: TextAlign,
        max_lines: Option<usize>,
    ) {
        let sanitized_width =
            max_width.and_then(|w| w.is_finite().then_some(sanitize_non_negative(w)));
        self.layout.break_all_lines(sanitized_width);
        self.layout
            .align(align.to_parley(), parley::AlignmentOptions::default());
        self.broken_max_width = sanitized_width;
        self.aligned = align;
        self.visible_lines = max_lines;
    }

    /// Returns the laid-out `[width, height]` in logical pixels, honoring any `max_lines` limit.
    #[must_use]
    pub fn size(&self) -> [f32; 2] {
        let limit = self.visible_line_limit();
        if limit == 0 {
            return [0.0, 0.0];
        }
        if limit >= self.layout.len() {
            let width = if self.include_trailing_whitespace {
                self.layout.full_width()
            } else {
                self.layout.width()
            };
            return [
                sanitize_non_negative(width),
                sanitize_non_negative(self.layout.height()),
            ];
        }

        let mut max_width = 0.0_f32;
        let mut height = 0.0_f32;
        for line in self.layout.lines().take(limit) {
            let metrics = line.metrics();
            max_width = max_width.max(line_extent_width(metrics, self.include_trailing_whitespace));
            height += sanitize_non_negative(metrics.line_height);
        }
        [sanitize_non_negative(max_width), sanitize_non_negative(height)]
    }

    /// Returns the number of visible lines in the layout, honoring any `max_lines` cap.
    #[must_use]
    pub fn line_count(&self) -> usize {
        self.visible_line_limit()
    }

    /// Returns `true` when there are zero visible lines.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.line_count() == 0
    }

    /// Returns the underlying Parley layout for glyph rasterization.
    #[must_use]
    pub(crate) fn parley_layout(&self) -> &parley::Layout<TextBrush> {
        &self.layout
    }

    /// Returns the clamped number of lines that should be measured and rasterized.
    #[must_use]
    pub(crate) fn visible_line_limit(&self) -> usize {
        match self.visible_lines {
            Some(limit) => limit.min(self.layout.len()),
            None => self.layout.len(),
        }
    }

    #[inline]
    fn to_parley_cursor(&self, cursor: TextCursor) -> parley::editing::Cursor {
        let norm_idx = self.crlf_map.orig_to_norm(cursor.index());
        let raw = parley::editing::Cursor::from_byte_index(
            &self.layout,
            norm_idx,
            cursor.affinity().to_parley(),
        );
        self.clamp_parley_cursor_to_visible(raw)
    }

    #[inline]
    fn decode_parley_cursor(&self, cursor: parley::editing::Cursor) -> TextCursor {
        let clamped = self.clamp_parley_cursor_to_visible(cursor);
        TextCursor::new(
            self.crlf_map.norm_to_orig(clamped.index()),
            TextAffinity::from_parley(clamped.affinity()),
        )
    }

    fn clamp_parley_cursor_to_visible(
        &self,
        cursor: parley::editing::Cursor,
    ) -> parley::editing::Cursor {
        let limit = self.visible_line_limit();
        if limit == 0 {
            return parley::editing::Cursor::from_byte_index(
                &self.layout,
                0,
                parley::Affinity::Downstream,
            );
        }
        if limit >= self.layout.len() {
            return cursor;
        }
        let Some(last_visible) = self.layout.get(limit - 1) else {
            return cursor;
        };
        let visible_end = last_visible.text_range().end;
        if cursor.index() > visible_end
            || (cursor.index() == visible_end && cursor.affinity() == parley::Affinity::Downstream)
        {
            parley::editing::Cursor::from_byte_index(
                &self.layout,
                visible_end,
                parley::Affinity::Upstream,
            )
        } else {
            cursor
        }
    }

    /// Hit-tests a layout-local logical `point` (`[x, y]`) to the nearest [`TextCursor`].
    #[must_use]
    pub fn cursor_from_point(&self, point: [f32; 2]) -> TextCursor {
        let limit = self.visible_line_limit();
        if limit == 0 {
            return TextCursor::default();
        }
        let x = sanitize_finite(point[0], 0.0);
        let mut y = sanitize_finite(point[1], 0.0);
        if limit < self.layout.len()
            && let Some(last_visible) = self.layout.get(limit - 1)
        {
            let max_y = (last_visible.metrics().block_max_coord - FIT_EPSILON)
                .max(last_visible.metrics().block_min_coord);
            y = y.min(max_y);
        }
        self.decode_parley_cursor(parley::editing::Cursor::from_point(&self.layout, x, y))
    }

    /// Resolves a UTF-8 byte `index` and [`TextAffinity`] to a valid cluster [`TextCursor`].
    #[must_use]
    pub fn cursor_from_byte_index(&self, index: usize, affinity: TextAffinity) -> TextCursor {
        if self.visible_line_limit() == 0 {
            return TextCursor::default();
        }
        let norm_idx = self.crlf_map.orig_to_norm(index);
        self.decode_parley_cursor(parley::editing::Cursor::from_byte_index(
            &self.layout,
            norm_idx,
            affinity.to_parley(),
        ))
    }

    /// Computes the visual caret rectangle for `cursor` with the requested logical `caret_width`.
    #[must_use]
    pub fn caret_rect(&self, cursor: TextCursor, caret_width: f32) -> TextRect {
        if self.visible_line_limit() == 0 {
            return TextRect::default();
        }
        let width = sanitize_non_negative(caret_width);
        let bbox = self.to_parley_cursor(cursor).geometry(&self.layout, width);
        rect_from_bbox(bbox)
    }

    /// Computes visual highlight rectangles spanning the selection between `anchor` and `focus`.
    #[must_use]
    pub fn selection_rects(&self, anchor: TextCursor, focus: TextCursor) -> Vec<TextRect> {
        let limit = self.visible_line_limit();
        if limit == 0 {
            return Vec::new();
        }
        let selection = parley::editing::Selection::new(
            self.to_parley_cursor(anchor),
            self.to_parley_cursor(focus),
        );
        let mut rects = Vec::new();
        selection.geometry_with(&self.layout, |bbox, line_idx| {
            if line_idx < limit {
                rects.push(rect_from_bbox(bbox));
            }
        });
        rects
    }

    /// Moves `cursor` one visual cluster to the left.
    #[must_use]
    pub fn move_cursor_left(&self, cursor: TextCursor) -> TextCursor {
        if self.visible_line_limit() == 0 {
            return TextCursor::default();
        }
        let next = self
            .to_parley_cursor(cursor)
            .previous_visual(&self.layout);
        self.decode_parley_cursor(next)
    }

    /// Moves `cursor` one visual cluster to the right.
    #[must_use]
    pub fn move_cursor_right(&self, cursor: TextCursor) -> TextCursor {
        if self.visible_line_limit() == 0 {
            return TextCursor::default();
        }
        let next = self.to_parley_cursor(cursor).next_visual(&self.layout);
        self.decode_parley_cursor(next)
    }

    /// Moves `cursor` up by one visual line while preserving horizontal position.
    #[must_use]
    pub fn move_cursor_up(&self, cursor: TextCursor) -> TextCursor {
        if self.visible_line_limit() == 0 {
            return TextCursor::default();
        }
        let selection = parley::editing::Selection::from(self.to_parley_cursor(cursor))
            .previous_line(&self.layout, false);
        self.decode_parley_cursor(selection.focus())
    }

    /// Moves `cursor` down by one visual line while preserving horizontal position.
    #[must_use]
    pub fn move_cursor_down(&self, cursor: TextCursor) -> TextCursor {
        if self.visible_line_limit() == 0 {
            return TextCursor::default();
        }
        let selection = parley::editing::Selection::from(self.to_parley_cursor(cursor))
            .next_line(&self.layout, false);
        self.decode_parley_cursor(selection.focus())
    }

    /// Moves `cursor` to the start of its current visual line.
    #[must_use]
    pub fn move_cursor_line_start(&self, cursor: TextCursor) -> TextCursor {
        if self.visible_line_limit() == 0 {
            return TextCursor::default();
        }
        let selection = parley::editing::Selection::from(self.to_parley_cursor(cursor))
            .line_start(&self.layout, false);
        self.decode_parley_cursor(selection.focus())
    }

    /// Moves `cursor` to the end of its current visual line.
    #[must_use]
    pub fn move_cursor_line_end(&self, cursor: TextCursor) -> TextCursor {
        if self.visible_line_limit() == 0 {
            return TextCursor::default();
        }
        let selection = parley::editing::Selection::from(self.to_parley_cursor(cursor))
            .line_end(&self.layout, false);
        self.decode_parley_cursor(selection.focus())
    }
}

/// Shapes a [`TextContent`] payload while the caller already holds the [`TextEngineInner`] lock.
fn shape_content_locked(
    inner: &mut TextEngineInner,
    content: &TextContent,
    base_style: &TextStyle,
    wrap: TextWrap,
) -> (parley::Layout<TextBrush>, CrlfMap, bool) {
    let full_text = content.full_text();
    let spans = match content {
        TextContent::Plain(_) => None,
        TextContent::Rich(spans) => Some(spans.as_slice()),
    };
    let decorated = style_has_decorations(base_style, spans);
    let (layout, crlf_map) = shape_text_locked(inner, full_text.as_ref(), spans, base_style, wrap);
    (layout, crlf_map, decorated)
}

/// Shapes `full_text` with `base_style` defaults and optional per-span property overrides.
fn shape_text_locked(
    inner: &mut TextEngineInner,
    full_text: &str,
    spans: Option<&[TextSpan]>,
    base_style: &TextStyle,
    wrap: TextWrap,
) -> (parley::Layout<TextBrush>, CrlfMap) {
    let (norm_text, crlf_map) = CrlfMap::normalize(full_text);
    let base_font_stack = base_style.parley_font_stack();
    let mut builder =
        inner
            .layout_cx
            .ranged_builder(&mut inner.font_cx, norm_text.as_ref(), 1.0, false);

    builder.push_default(parley::StyleProperty::FontFamily(parley::FontFamily::from(
        base_font_stack.as_slice(),
    )));
    builder.push_default(parley::StyleProperty::FontSize(base_style.size()));
    builder.push_default(parley::StyleProperty::FontWeight(
        base_style.weight().to_parley(),
    ));
    builder.push_default(parley::StyleProperty::FontStyle(
        base_style.style().to_parley(),
    ));
    builder.push_default(parley::StyleProperty::Brush(TextBrush(
        base_style.text_color(),
    )));
    builder.push_default(parley::StyleProperty::LineHeight(
        base_style.height().to_parley(),
    ));
    builder.push_default(parley::StyleProperty::LetterSpacing(base_style.spacing()));
    builder.push_default(parley::StyleProperty::Underline(
        base_style.has_underline(),
    ));
    builder.push_default(parley::StyleProperty::Strikethrough(
        base_style.has_strikethrough(),
    ));
    builder.push_default(parley::StyleProperty::OverflowWrap(
        parley::OverflowWrap::Normal,
    ));
    builder.push_default(parley::StyleProperty::TextWrapMode(match wrap {
        TextWrap::Wrap => parley::TextWrapMode::Wrap,
        TextWrap::NoWrap => parley::TextWrapMode::NoWrap,
    }));

    if let Some(spans) = spans {
        let mut cursor = 0usize;
        for span in spans {
            let span_len = span.text().len();
            let orig_start = cursor;
            let orig_end = cursor + span_len;
            cursor = orig_end;
            let norm_start = crlf_map.orig_to_norm(orig_start);
            let norm_end = crlf_map.orig_to_norm(orig_end);
            if norm_start >= norm_end {
                continue;
            }
            let range = norm_start..norm_end;
            if let Some(family) = span.family() {
                let mut stack = Vec::with_capacity(1 + base_style.fallback_families().len());
                stack.push(family.to_parley());
                stack.extend(
                    base_style
                        .fallback_families()
                        .iter()
                        .map(FontFamily::to_parley),
                );
                builder.push(
                    parley::StyleProperty::FontFamily(parley::FontFamily::from(stack.as_slice())),
                    range.clone(),
                );
            }
            if let Some(size) = span.size() {
                builder.push(parley::StyleProperty::FontSize(size), range.clone());
            }
            if let Some(weight) = span.weight() {
                builder.push(
                    parley::StyleProperty::FontWeight(weight.to_parley()),
                    range.clone(),
                );
            }
            if let Some(style) = span.style() {
                builder.push(
                    parley::StyleProperty::FontStyle(style.to_parley()),
                    range.clone(),
                );
            }
            if let Some(color) = span.text_color() {
                builder.push(
                    parley::StyleProperty::Brush(TextBrush(color)),
                    range.clone(),
                );
            }
            if let Some(line_height) = span.height() {
                builder.push(
                    parley::StyleProperty::LineHeight(line_height.to_parley()),
                    range.clone(),
                );
            }
            if let Some(spacing) = span.spacing() {
                builder.push(parley::StyleProperty::LetterSpacing(spacing), range.clone());
            }
            if let Some(underline) = span.has_underline() {
                builder.push(parley::StyleProperty::Underline(underline), range.clone());
            }
            if let Some(strikethrough) = span.has_strikethrough() {
                builder.push(
                    parley::StyleProperty::Strikethrough(strikethrough),
                    range.clone(),
                );
            }
        }
    }

    (builder.build(norm_text.as_ref()), crlf_map)
}

/// Concatenates the UTF-8 text of a span slice without allocating for empty or single-span inputs.
#[must_use]
fn concat_span_text(spans: &[TextSpan]) -> Cow<'_, str> {
    match spans {
        [] => Cow::Borrowed(""),
        [single] => Cow::Borrowed(single.text()),
        many => {
            let total_len: usize = many.iter().map(|span| span.text().len()).sum();
            let mut combined = String::with_capacity(total_len);
            for span in many {
                combined.push_str(span.text());
            }
            Cow::Owned(combined)
        }
    }
}

/// Computes sanitized intrinsic minimum and maximum widths directly from an unaligned layout.
#[inline]
#[must_use]
fn compute_content_widths(layout: &parley::Layout<TextBrush>) -> ContentWidths {
    let cw = layout.calculate_content_widths();
    let min = sanitize_non_negative(cw.min);
    let max = sanitize_non_negative(cw.max).max(min);
    ContentWidths { min, max }
}

/// Returns `true` when base style or any span enables visible underline or strikethrough.
#[inline]
#[must_use]
fn style_has_decorations(base: &TextStyle, spans: Option<&[TextSpan]>) -> bool {
    if base.has_underline() || base.has_strikethrough() {
        return true;
    }
    spans.is_some_and(|list| {
        list.iter()
            .any(|s| s.has_underline() == Some(true) || s.has_strikethrough() == Some(true))
    })
}

/// Strips only a single trailing line terminator (`\r\n`, `\n`, or `\r`) from `text`.
#[inline]
#[must_use]
fn strip_single_trailing_newline(text: &str) -> &str {
    text.strip_suffix("\r\n")
        .or_else(|| text.strip_suffix('\n'))
        .or_else(|| text.strip_suffix('\r'))
        .unwrap_or(text)
}

/// Computes the horizontal extent of a single line, optionally including trailing whitespace
/// when text decorations (underline/strikethrough) make trailing spaces visible.
#[inline]
#[must_use]
fn line_extent_width(metrics: &parley::LineMetrics, include_trailing_whitespace: bool) -> f32 {
    let base = metrics.inline_min_coord + metrics.advance;
    if include_trailing_whitespace {
        sanitize_non_negative(base)
    } else {
        sanitize_non_negative(base - metrics.trailing_whitespace)
    }
}

/// Converts a Parley [`parley::BoundingBox`] into a sanitized [`TextRect`].
#[inline]
#[must_use]
fn rect_from_bbox(bbox: parley::BoundingBox) -> TextRect {
    TextRect {
        x: sanitize_finite(bbox.x0 as f32, 0.0),
        y: sanitize_finite(bbox.y0 as f32, 0.0),
        width: sanitize_non_negative(bbox.width() as f32),
        height: sanitize_non_negative(bbox.height() as f32),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Color;
    use std::path::Path;

    fn load_noto_sans_jp_bytes() -> Option<Arc<[u8]>> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../matcha-web/src/assets/NotoSansJP-VF.ttf");
        std::fs::read(&path).ok().map(Arc::from)
    }

    fn engine_with_noto_sans_jp() -> TextEngine {
        if let Some(bytes) = load_noto_sans_jp_bytes() {
            let engine = TextEngine::empty();
            let faces = engine.register_font_bytes(bytes);
            assert!(faces >= 1, "expected NotoSansJP-VF.ttf to register >= 1 face");
            assert!(
                engine.set_generic_family(GenericFamily::SansSerif, "Noto Sans JP"),
                "expected Noto Sans JP family to be registered"
            );
            engine
        } else {
            TextEngine::new()
        }
    }

    #[test]
    fn engine_and_layout_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync + 'static>() {}
        assert_send_sync::<TextEngine>();
        assert_send_sync::<TextLayout>();
    }

    #[test]
    fn explicit_font_registration_and_generation_counter() {
        let engine = TextEngine::empty();
        assert_eq!(engine.font_generation(), 0);

        // Unregistered family fails without incrementing generation.
        assert!(!engine.set_generic_family(GenericFamily::SansSerif, "NoSuchFontFamily"));
        assert_eq!(engine.font_generation(), 0);

        // Registering invalid bytes registers 0 faces and does not bump generation.
        assert_eq!(engine.register_font_bytes(Vec::<u8>::new()), 0);
        assert_eq!(engine.font_generation(), 0);

        // Registering Noto Sans JP bumps generation and allows generic-family binding.
        if let Some(font_bytes) = load_noto_sans_jp_bytes() {
            let faces = engine.register_font_bytes(font_bytes);
            assert!(faces >= 1);
            assert_eq!(engine.font_generation(), 1);

            assert!(engine.set_generic_family(GenericFamily::SansSerif, "Noto Sans JP"));
            assert_eq!(engine.font_generation(), 2);

            assert!(engine.set_generic_family(GenericFamily::SystemUi, "Noto Sans JP"));
            assert_eq!(engine.font_generation(), 3);
        }
    }

    #[test]
    fn ellipsis_preserves_intentional_blank_lines_before_cutoff() {
        let engine = engine_with_noto_sans_jp();
        let style = TextStyle::new().font_size(16.0);
        let content = TextContent::Plain("A\n\nB".to_string());
        let ellipsized = engine
            .shape_ellipsized(
                &content,
                &style,
                200.0,
                TextWrap::Wrap,
                TextAlign::Start,
                Some(2),
                None,
            )
            .expect("3 lines capped at 2 must ellipsize");
        assert_eq!(
            ellipsized.line_count(),
            2,
            "A\\n\\nB capped at 2 lines must retain the blank line for the ellipsis"
        );
    }

    #[test]
    fn latin_and_japanese_wrapping_and_content_widths() {
        let engine = engine_with_noto_sans_jp();
        let style = TextStyle::new().font_size(16.0);

        let mut latin = engine.shape_plain("Hello world from Matcha text engine", &style);
        let cw = latin.content_widths();
        assert!(cw.min > 0.0);
        assert!(cw.max > cw.min);

        latin.break_lines(None, TextAlign::Start, None);
        assert_eq!(latin.line_count(), 1);
        let single_size = latin.size();
        assert!(single_size[0] > 0.0);
        assert!(single_size[1] > 0.0);

        // Wrapping at a width strictly between min and max produces multiple lines.
        let wrap_w = (cw.min + cw.max) * 0.5;
        latin.break_lines(Some(wrap_w), TextAlign::Center, None);
        assert!(latin.line_count() >= 2);
        let wrapped_size = latin.size();
        assert!(wrapped_size[1] > single_size[1]);

        // Applying max_lines caps line_count and vertical size.
        latin.break_lines(Some(wrap_w), TextAlign::Start, Some(1));
        assert_eq!(latin.line_count(), 1);
        assert!(latin.size()[1] < wrapped_size[1]);

        // max_lines == Some(0) reports empty layout.
        latin.break_lines(Some(wrap_w), TextAlign::Start, Some(0));
        assert_eq!(latin.line_count(), 0);
        assert!(latin.is_empty());
        assert_eq!(latin.size(), [0.0, 0.0]);

        // Japanese/CJK text wraps cleanly across characters.
        let mut jp = engine.shape_plain("日本語のテキストが正しく折り返されることを確認します。", &style);
        let jp_cw = jp.content_widths();
        assert!(jp_cw.min > 0.0);
        assert!(jp_cw.max > jp_cw.min);

        jp.break_lines(Some(jp_cw.max * 0.4), TextAlign::Start, None);
        assert!(jp.line_count() >= 2);
        assert!(jp.size()[0] <= jp_cw.max * 0.4 + 2.0);
    }

    #[test]
    fn rich_spans_shape_without_panicking_and_handle_empty_and_malformed_constraints() {
        let engine = engine_with_noto_sans_jp();
        let base = TextStyle::new().font_size(14.0).color(Color::BLACK);
        let spans = [
            TextSpan::new("Matcha ").color(Color::rgb(0.1, 0.5, 0.2)),
            TextSpan::new("テキスト").font_size(20.0).underline(true),
            TextSpan::new(" engine").strikethrough(true),
        ];

        let mut rich = engine.shape_rich(&spans, &base);
        rich.break_lines(Some(f32::NAN), TextAlign::Start, None);
        assert_eq!(rich.line_count(), 1);
        assert!(rich.size()[0] > 0.0);

        rich.break_lines(Some(f32::INFINITY), TextAlign::End, None);
        assert_eq!(rich.line_count(), 1);

        rich.break_lines(Some(-20.0), TextAlign::Start, None);
        assert!(rich.line_count() >= 1);

        let mut empty = engine.shape_plain("", &base);
        empty.break_lines(Some(100.0), TextAlign::Start, None);
        assert_eq!(empty.content_widths(), ContentWidths { min: 0.0, max: 0.0 });
        assert!(empty.selection_rects(TextCursor::default(), TextCursor::default()).is_empty());
        let caret = empty.caret_rect(TextCursor::default(), f32::NAN);
        assert_eq!(caret.width, 0.0);
    }

    #[test]
    fn cursor_hit_test_caret_selection_and_navigation() {
        let engine = engine_with_noto_sans_jp();
        let style = TextStyle::new().font_size(16.0);
        let text = "Hello world\n日本語テスト";
        let mut layout = engine.shape_plain(text, &style);
        layout.break_lines(None, TextAlign::Start, None);
        assert_eq!(layout.line_count(), 2);

        // Start of line 0.
        let start = layout.cursor_from_byte_index(0, TextAffinity::Downstream);
        assert_eq!(start.index(), 0);
        let start_caret = layout.caret_rect(start, 2.0);
        assert_eq!(start_caret.width, 2.0);
        assert!(start_caret.height > 0.0);

        // Move right -> advances index and caret x coordinate.
        let after_h = layout.move_cursor_right(start);
        assert_eq!(after_h.index(), 1);
        let after_h_caret = layout.caret_rect(after_h, 2.0);
        assert!(after_h_caret.x > start_caret.x);

        // Move left -> returns to 0.
        let back = layout.move_cursor_left(after_h);
        assert_eq!(back.index(), 0);

        // Line end on line 0 lands before '\n' (byte 11).
        let line0_end = layout.move_cursor_line_end(start);
        assert_eq!(line0_end.index(), "Hello world".len());

        // Line start from line0_end returns to 0.
        let line0_start = layout.move_cursor_line_start(line0_end);
        assert_eq!(line0_start.index(), 0);

        // Move down from line 0 lands on line 1 (after '\n', byte >= 12).
        let on_line1 = layout.move_cursor_down(after_h);
        assert!(on_line1.index() >= "Hello world\n".len());
        let line1_caret = layout.caret_rect(on_line1, 2.0);
        assert!(line1_caret.y > start_caret.y);

        // Move up returns to line 0.
        let back_to_line0 = layout.move_cursor_up(on_line1);
        assert!(back_to_line0.index() <= "Hello world".len());

        // Hit-test near caret of `after_h` resolves close to line 0.
        let hit = layout.cursor_from_point([after_h_caret.x, after_h_caret.y + after_h_caret.height * 0.5]);
        assert!(hit.index() <= "Hello world".len());

        // Hit-test with NaN coordinates does not panic.
        let _ = layout.cursor_from_point([f32::NAN, f32::INFINITY]);

        // Multi-line selection spans both lines and yields >= 2 rects.
        let end_cursor = layout.cursor_from_byte_index(text.len(), TextAffinity::Upstream);
        let rects = layout.selection_rects(after_h, end_cursor);
        assert!(rects.len() >= 2, "expected selection rects across both lines, got {}", rects.len());
        for rect in &rects {
            assert!(rect.width > 0.0);
            assert!(rect.height > 0.0);
        }

        // Collapsed selection yields no rects.
        assert!(layout.selection_rects(after_h, after_h).is_empty());
    }

    #[test]
    fn shape_ellipsized_handles_narrow_width_max_lines_and_cjk() {
        let engine = engine_with_noto_sans_jp();
        let style = TextStyle::new().font_size(16.0);

        // Short text that already fits returns None.
        let short = TextContent::Plain("Hi".to_owned());
        let no_trunc = engine.shape_ellipsized(
            &short,
            &style,
            200.0,
            TextWrap::Wrap,
            TextAlign::Start,
            Some(2),
            None,
        );
        assert!(no_trunc.is_none());

        // Long Japanese text constrained to narrow width and max_lines = 2 truncates cleanly.
        let long_jp = TextContent::Plain(
            "長い日本語の文章が狭い幅と最大行数で省略記号付きに切り詰められるテストです。".to_owned(),
        );
        let narrow = 90.0;
        let ellipsized = engine.shape_ellipsized(
            &long_jp,
            &style,
            narrow,
            TextWrap::Wrap,
            TextAlign::Start,
            Some(2),
            None,
        );
        let Some(ellipsized) = ellipsized else {
            panic!("expected long Japanese text to be ellipsized");
        };
        assert!(ellipsized.line_count() <= 2);
        assert!(ellipsized.line_count() >= 1);
        assert!(ellipsized.size()[0] <= narrow + 1.0);

        // NoWrap single line overflowing max_width truncates into 1 line within max_width.
        let long_latin = TextContent::Plain("The quick brown fox jumps over the lazy dog".to_owned());
        let nowrap_w = 80.0;
        let nowrap_ellipsized = engine.shape_ellipsized(
            &long_latin,
            &style,
            nowrap_w,
            TextWrap::NoWrap,
            TextAlign::Start,
            None,
            None,
        );
        let Some(nowrap_ellipsized) = nowrap_ellipsized else {
            panic!("expected long NoWrap text to be ellipsized");
        };
        assert_eq!(nowrap_ellipsized.line_count(), 1);
        assert!(nowrap_ellipsized.size()[0] <= nowrap_w + 1.0);

        // Rich content truncation preserves valid layout within max_lines = 1.
        let rich = TextContent::Rich(vec![
            TextSpan::new("Prefix: ").color(Color::rgb(0.2, 0.2, 0.8)),
            TextSpan::new("長い日本語テキストが続きます").color(Color::rgb(0.8, 0.2, 0.2)),
        ]);
        let rich_ellipsized = engine.shape_ellipsized(
            &rich,
            &style,
            100.0,
            TextWrap::Wrap,
            TextAlign::Start,
            Some(1),
            None,
        );
        let Some(rich_ellipsized) = rich_ellipsized else {
            panic!("expected rich text to be ellipsized");
        };
        assert_eq!(rich_ellipsized.line_count(), 1);
        assert!(rich_ellipsized.size()[0] <= 100.0 + 1.0);
    }
}
