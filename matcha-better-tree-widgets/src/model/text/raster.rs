//! CPU glyph rasterization, bounded LRU glyph caching, and scalable GPU texture generation.
//!
//! `render-interface` composites all color textures in premultiplied linear RGBA
//! (`Rgba16Float`), while Parley produces positioned glyph runs in logical layout coordinates.
//! Rasterizing each visible text block with `swash` into a single
//! [`TextureDescriptor::scalable`] texture (backed by a `Context`-scoped bounded
//! [`glyph_cache::GlyphCache`]) keeps draw call counts minimal, preserves crisp output when
//! the renderer selects a HiDPI physical target resolution, and works uniformly with
//! [`PrepareOutputLayout::AnyRegion`].
//!
//! Automatic multi-tile splitting for very large text blocks is deferred until
//! `render-interface` exposes device texture limits (tracked in `todo.md`).

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::{Arc, LazyLock, Mutex};

use glyph_cache::GlyphCache;
use matcha_better_tree::context::Context;
use matcha_better_tree::widget::Paint;
use nalgebra::{Matrix4, Vector3};
use parley::PositionedLayoutItem;
use parley::fontique::Synthesis;
use render_interface::{PrepareOutputLayout, TextureDescriptor, TextureSource};
use swash::scale::image::Content as SwashContent;
use swash::scale::{Render, ScaleContext, Source, StrikeWith};
use swash::zeno::{Angle, Format, Transform, Vector};
use swash::{CacheKey, FontRef};

use crate::model::color::{
    Color, premultiplied_linear_f32_to_f16_bytes, sanitize_unit, srgb_to_linear,
};

use super::engine::TextLayout;

/// Maximum number of rasterized glyph entries retained per `Context` glyph cache.
const GLYPH_CACHE_CAPACITY: NonZeroUsize = NonZeroUsize::MIN.saturating_add(4095);

/// Maximum bitmap byte size eligible for retention inside [`GlyphRasterStore`].
///
/// Caps worst-case retained memory (`4096 * 64 KiB <= 256 MiB`) while keeping ordinary
/// UI and display glyphs cached.
const MAX_CACHED_GLYPH_BYTES: usize = 64 * 1024;

/// Upper bound on scaled font size (in physical pixels) passed to `swash` to prevent
/// pathological single-glyph allocations before renderer descriptor validation.
const MAX_RASTER_FONT_SIZE: f32 = 4096.0;

/// Maximum number of parsed `swash` font keys cached alongside `ScaleContext`.
const FONT_KEY_CACHE_LIMIT: usize = 64;

/// Logical pixel padding added around tight glyph/decoration bounds so subpixel
/// positioning and fractional HiDPI scales never clip overhanging strokes.
const LOGICAL_BBOX_PADDING: f32 = 1.0;

/// Precomputed 8-bit sRGB to linear-light lookup table for color glyph compositing.
static SRGB_U8_TO_LINEAR: LazyLock<[f32; 256]> =
    LazyLock::new(|| std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0)));

/// Priority order of glyph sources passed to `swash::scale::Render`.
const SWASH_SOURCES: &[Source] = &[
    Source::ColorOutline(0),
    Source::ColorBitmap(StrikeWith::BestFit),
    Source::Outline,
];

/// Cache key identifying a single rasterized glyph bitmap in [`GlyphRasterStore`].
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct GlyphKey {
    font_id: u64,
    font_index: u32,
    glyph_id: u16,
    font_size_q8: u32,
    aspect_q8: u16,
    subpixel_x_bin: u8,
    coords_hash: u64,
    synthesis_bits: u32,
    /// Non-zero only for fonts with COLR color outlines (`0x00RRGGBB`); monochrome
    /// outline glyphs always use `0` so they stay shared across foreground colors.
    colr_fg_rgb: u32,
}

#[derive(Clone)]
enum CachedGlyphContent {
    Empty,
    Mask(Arc<[u8]>),
    /// Premultiplied sRGB RGBA bytes produced by `swash` `Source::ColorOutline`.
    ColorPremulSrgb(Arc<[u8]>),
    /// Straight sRGB RGBA bytes produced by `swash` `Source::ColorBitmap`.
    ColorStraightSrgb(Arc<[u8]>),
}

#[derive(Clone)]
struct CachedGlyph {
    left: i32,
    top: i32,
    width: u32,
    height: u32,
    content: CachedGlyphContent,
}

impl CachedGlyph {
    fn empty() -> Self {
        Self {
            left: 0,
            top: 0,
            width: 0,
            height: 0,
            content: CachedGlyphContent::Empty,
        }
    }

    fn is_empty(&self) -> bool {
        self.width == 0
            || self.height == 0
            || matches!(self.content, CachedGlyphContent::Empty)
    }
    fn byte_len(&self) -> usize {
        match &self.content {
            CachedGlyphContent::Empty => 0,
            CachedGlyphContent::Mask(data)
            | CachedGlyphContent::ColorPremulSrgb(data)
            | CachedGlyphContent::ColorStraightSrgb(data) => data.len(),
        }
    }
}

#[derive(Clone, Copy)]
struct CachedFontMeta {
    offset: u32,
    key: CacheKey,
    has_color_outlines: bool,
}

struct GlyphRasterInner {
    scale_cx: ScaleContext,
    cache: GlyphCache<GlyphKey, CachedGlyph>,
    font_keys: HashMap<(u64, u32), CachedFontMeta>,
}

impl Default for GlyphRasterInner {
    fn default() -> Self {
        Self {
            scale_cx: ScaleContext::new(),
            cache: GlyphCache::new(GLYPH_CACHE_CAPACITY),
            font_keys: HashMap::new(),
        }
    }
}

/// Parameters identifying a glyph rasterization lookup in [`GlyphRasterStore`].
struct GlyphRequest<'a> {
    font_id: u64,
    font_data: &'a [u8],
    font_index: u32,
    glyph_id: u16,
    scaled_font_size: f32,
    /// Horizontal-to-vertical aspect ratio (`scale_x / scale_y`) for nonuniform `Scalable` targets.
    aspect_x: f32,
    subpixel_x_bin: u8,
    coords: &'a [i16],
    synthesis: Synthesis,
    foreground_srgb: [u8; 4],
}

/// Thread-safe `Context`-scoped CPU glyph rasterization cache.
#[derive(Default)]
struct GlyphRasterStore {
    inner: Mutex<GlyphRasterInner>,
}

impl GlyphRasterStore {
    fn get_or_rasterize(&self, req: &GlyphRequest<'_>) -> CachedGlyph {
        if !req.scaled_font_size.is_finite()
            || req.scaled_font_size <= 0.0
            || req.scaled_font_size > MAX_RASTER_FONT_SIZE
            || !req.aspect_x.is_finite()
            || req.aspect_x <= 0.0
        {
            return CachedGlyph::empty();
        }
        let font_size_q8 = (req.scaled_font_size * 256.0)
            .round()
            .clamp(1.0, u32::MAX as f32) as u32;
        let render_size = font_size_q8 as f32 / 256.0;
        let aspect_q8 = (req.aspect_x * 256.0)
            .round()
            .clamp(1.0, u16::MAX as f32) as u16;
        let render_aspect = f32::from(aspect_q8) / 256.0;
        let subpixel_x = f32::from(req.subpixel_x_bin) * 0.25;

        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let GlyphRasterInner {
            scale_cx,
            cache,
            font_keys,
        } = &mut *inner;

        let Some((font_ref, has_color_outlines)) =
            resolve_font_ref(font_keys, req.font_id, req.font_data, req.font_index)
        else {
            return CachedGlyph::empty();
        };
        let colr_fg_rgb = if has_color_outlines {
            (u32::from(req.foreground_srgb[0]) << 16)
                | (u32::from(req.foreground_srgb[1]) << 8)
                | u32::from(req.foreground_srgb[2])
        } else {
            0
        };

        let key = GlyphKey {
            font_id: req.font_id,
            font_index: req.font_index,
            glyph_id: req.glyph_id,
            font_size_q8,
            aspect_q8,
            subpixel_x_bin: req.subpixel_x_bin,
            coords_hash: hash_coords(req.coords),
            synthesis_bits: pack_synthesis(req.synthesis),
            colr_fg_rgb,
        };

        let mut oversized: Option<CachedGlyph> = None;
        if let Some(cached) = cache.get_or_insert_with(key, || {
            let g = rasterize_glyph(scale_cx, font_ref, req, render_size, render_aspect, subpixel_x);
            if g.byte_len() > MAX_CACHED_GLYPH_BYTES {
                oversized = Some(g);
                CachedGlyph::empty()
            } else {
                g
            }
        }) {
            if let Some(large) = oversized {
                return large;
            }
            if !cached.is_empty() || render_size <= 64.0 {
                return cached.clone();
            }
            // Large non-retained entry fell back to empty placeholder; rasterize on demand.
            return rasterize_glyph(scale_cx, font_ref, req, render_size, render_aspect, subpixel_x);
        }

        // All cache entries were touched within the current batch; advance the batch
        // once so LRU eviction can proceed cleanly without ever failing.
        cache.new_batch();
        if let Some(cached) = cache.get_or_insert_with(key, || {
            let g = rasterize_glyph(scale_cx, font_ref, req, render_size, render_aspect, subpixel_x);
            if g.byte_len() > MAX_CACHED_GLYPH_BYTES {
                oversized = Some(g);
                CachedGlyph::empty()
            } else {
                g
            }
        }) {
            if let Some(large) = oversized {
                return large;
            }
            return cached.clone();
        }

        rasterize_glyph(scale_cx, font_ref, req, render_size, render_aspect, subpixel_x)
    }
}

fn rasterize_glyph(
    scale_cx: &mut ScaleContext,
    font_ref: FontRef<'_>,
    req: &GlyphRequest<'_>,
    font_size: f32,
    aspect_x: f32,
    subpixel_x: f32,
) -> CachedGlyph {
    let mut scaler = scale_cx
        .builder(font_ref)
        .size(font_size)
        .hint(true)
        .normalized_coords(req.coords)
        .build();

    let mut render = Render::new(SWASH_SOURCES);
    render
        .format(Format::Alpha)
        .default_color(req.foreground_srgb)
        .offset(Vector::new(subpixel_x, 0.0));
    if req.synthesis.embolden() {
        render.embolden(0.5);
    }

    let skew_x = req
        .synthesis
        .skew()
        .filter(|deg| deg.is_finite() && *deg != 0.0);
    let nonuniform_x = (aspect_x - 1.0).abs() > 1e-4;
    let transform = match (nonuniform_x, skew_x) {
        (false, None) => None,
        (true, None) => Some(Transform::scale(aspect_x, 1.0)),
        (false, Some(angle_deg)) => Some(Transform::skew(
            Angle::from_degrees(angle_deg),
            Angle::ZERO,
        )),
        (true, Some(angle_deg)) => Some(
            Transform::skew(Angle::from_degrees(angle_deg), Angle::ZERO)
                .then_scale(aspect_x, 1.0),
        ),
    };
    if let Some(transform) = transform {
        render.transform(Some(transform));
    }

    let Some(image) = render.render(&mut scaler, req.glyph_id) else {
        return CachedGlyph::empty();
    };
    let width = image.placement.width;
    let height = image.placement.height;
    if width == 0 || height == 0 {
        return CachedGlyph::empty();
    }

    let content = match image.content {
        SwashContent::Mask => {
            let expected = (width as usize).saturating_mul(height as usize);
            if image.data.len() < expected {
                return CachedGlyph::empty();
            }
            CachedGlyphContent::Mask(Arc::from(image.data))
        }
        SwashContent::Color => {
            let expected = (width as usize)
                .saturating_mul(height as usize)
                .saturating_mul(4);
            if image.data.len() < expected {
                return CachedGlyph::empty();
            }
            match image.source {
                Source::ColorOutline(_) => CachedGlyphContent::ColorPremulSrgb(Arc::from(image.data)),
                _ => CachedGlyphContent::ColorStraightSrgb(Arc::from(image.data)),
            }
        }
        SwashContent::SubpixelMask => {
            // We request `Format::Alpha`, so `SubpixelMask` is not expected,
            // but guard safely without panicking.
            return CachedGlyph::empty();
        }
    };

    CachedGlyph {
        left: image.placement.left,
        top: image.placement.top,
        width,
        height,
        content,
    }
}

fn resolve_font_ref<'a>(
    font_keys: &mut HashMap<(u64, u32), CachedFontMeta>,
    font_id: u64,
    font_data: &'a [u8],
    font_index: u32,
) -> Option<(FontRef<'a>, bool)> {
    if let Some(&meta) = font_keys.get(&(font_id, font_index))
        && (meta.offset as usize) < font_data.len()
    {
        return Some((
            FontRef {
                data: font_data,
                offset: meta.offset,
                key: meta.key,
            },
            meta.has_color_outlines,
        ));
    }

    let font_ref = FontRef::from_index(font_data, font_index as usize)?;
    let has_color_outlines = font_ref.color_palettes().len() > 0;
    if font_keys.len() >= FONT_KEY_CACHE_LIMIT {
        font_keys.clear();
    }
    font_keys.insert(
        (font_id, font_index),
        CachedFontMeta {
            offset: font_ref.offset,
            key: font_ref.key,
            has_color_outlines,
        },
    );
    Some((font_ref, has_color_outlines))
}

/// Computes a stable 64-bit FNV-1a hash of normalized variation coordinates.
#[inline]
fn hash_coords(coords: &[i16]) -> u64 {
    if coords.is_empty() {
        return 0;
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &c in coords {
        for b in c.to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// Packs synthesis flags (embolden + quantized skew angle) into a cache-key word.
#[inline]
fn pack_synthesis(synthesis: Synthesis) -> u32 {
    let embolden = u32::from(synthesis.embolden());
    let skew_q8 = synthesis
        .skew()
        .filter(|deg| deg.is_finite() && *deg != 0.0)
        .map_or(0i16, |deg| {
            (deg.clamp(-90.0, 90.0) * 256.0).round() as i16
        });
    (u32::from(skew_q8 as u16) << 1) | embolden
}

#[inline]
fn quantize_subpixel_x(px: f32) -> (i32, u8) {
    let floor = px.floor();
    let frac = px - floor;
    let bin = ((frac * 4.0).floor() as i32).clamp(0, 3) as u8;
    (floor as i32, bin)
}

#[derive(Clone, Copy)]
struct LogicalBox {
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
}

impl LogicalBox {
    fn include_rect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32) {
        if x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite() {
            self.min_x = self.min_x.min(x0);
            self.min_y = self.min_y.min(y0);
            self.max_x = self.max_x.max(x1);
            self.max_y = self.max_y.max(y1);
        }
    }
}

/// Collects per-glyph invisibility flags (whitespace or control cluster) for a shaping run
/// in a single linear pass so multi-span rich lines never walk prefix clusters quadratically.
fn collect_run_invisible_flags(
    run: &parley::Run<'_, super::style::TextBrush>,
    out: &mut Vec<bool>,
) {
    out.clear();
    for cluster in run.visual_clusters() {
        let ch = cluster.source_char();
        let invisible = ch.is_whitespace() || ch.is_control();
        for _ in cluster.glyphs() {
            out.push(invisible);
        }
    }
}

#[inline]
fn color_to_srgb_u8(color: Color) -> [u8; 4] {
    [
        (color.r() * 255.0).round().clamp(0.0, 255.0) as u8,
        (color.g() * 255.0).round().clamp(0.0, 255.0) as u8,
        (color.b() * 255.0).round().clamp(0.0, 255.0) as u8,
        255,
    ]
}

/// Validates that `phys_size` fits within both CPU allocation limits (`isize::MAX`) and
/// WebGPU's padded staging-buffer limit before allocating rasterization buffers.
fn preflight_texture_alloc(
    phys_size: [u32; 2],
    max_buffer_size: u64,
) -> Result<(usize, usize), render_interface::PrepareError> {
    let [w, h] = phys_size;
    if w == 0 || h == 0 {
        return Err("text texture dimensions must be nonzero".into());
    }
    let row_bytes = w.checked_mul(8).ok_or("text texture row size overflow")?;
    let padded_row = row_bytes
        .checked_next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        .ok_or("text texture padded row overflow")?;
    let staging_bytes = u64::from(padded_row)
        .checked_mul(u64::from(h))
        .ok_or("text texture staging size overflow")?;
    if staging_bytes > max_buffer_size {
        return Err("text texture upload exceeds device max_buffer_size".into());
    }
    if usize::try_from(staging_bytes).ok().is_none_or(|n| n > isize::MAX as usize) {
        return Err("text texture staging allocation exceeds addressable memory".into());
    }
    let pixel_count = usize::try_from(w)
        .ok()
        .and_then(|wu| usize::try_from(h).ok().and_then(|hu| wu.checked_mul(hu)))
        .ok_or("text texture pixel count overflow")?;
    let accum_bytes = pixel_count
        .checked_mul(std::mem::size_of::<[f32; 4]>())
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or("text accumulator allocation exceeds addressable memory")?;
    let _ = accum_bytes;
    let f16_bytes = pixel_count
        .checked_mul(8)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or("text f16 buffer allocation exceeds addressable memory")?;
    Ok((pixel_count, f16_bytes))
}

/// Tight logical bounding box covering all visible ink (glyphs and decorations) in `layout`.
///
/// Returns `None` when the visible lines produce no visible ink (for example, empty text,
/// whitespace-only text without decorations, or fully transparent brushes).
fn compute_ink_bounds(layout: &TextLayout, store: &GlyphRasterStore) -> Option<[f32; 4]> {
    let visible_limit = layout.visible_line_limit();
    if visible_limit == 0 {
        return None;
    }

    let mut bbox: Option<LogicalBox> = None;
    let mut expand = |x0: f32, y0: f32, x1: f32, y1: f32| {
        if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite())
            || x1 <= x0
            || y1 <= y0
        {
            return;
        }
        match &mut bbox {
            Some(existing) => existing.include_rect(x0, y0, x1, y1),
            None => {
                bbox = Some(LogicalBox {
                    min_x: x0,
                    min_y: y0,
                    max_x: x1,
                    max_y: y1,
                });
            }
        }
    };

    let mut run_invisible: Vec<bool> = Vec::new();
    for line in layout.parley_layout().lines().take(visible_limit) {
        let mut prev_run_index: Option<usize> = None;
        let mut run_glyph_cursor: usize = 0;

        for item in line.items() {
            let PositionedLayoutItem::GlyphRun(glyph_run) = item else {
                continue;
            };
            let run = glyph_run.run();
            let run_idx = run.index();
            if prev_run_index != Some(run_idx) {
                prev_run_index = Some(run_idx);
                run_glyph_cursor = 0;
                collect_run_invisible_flags(run, &mut run_invisible);
            }

            let style = glyph_run.style();
            let run_metrics = run.metrics();
            let run_x0 = glyph_run.offset();
            let run_x1 = run_x0 + glyph_run.advance();
            let baseline = glyph_run.baseline();

            if run_x1 > run_x0 {
                if let Some(underline) = &style.underline
                    && !underline.brush.0.is_transparent()
                {
                    let offset = underline.offset.unwrap_or(run_metrics.underline_offset);
                    let size = underline.size.unwrap_or(run_metrics.underline_size);
                    if offset.is_finite() && size.is_finite() && size > 0.0 {
                        let y0 = baseline - offset;
                        expand(run_x0, y0, run_x1, y0 + size);
                    }
                }
                if let Some(strikethrough) = &style.strikethrough
                    && !strikethrough.brush.0.is_transparent()
                {
                    let offset = strikethrough
                        .offset
                        .unwrap_or(run_metrics.strikethrough_offset);
                    let size = strikethrough.size.unwrap_or(run_metrics.strikethrough_size);
                    if offset.is_finite() && size.is_finite() && size > 0.0 {
                        let y0 = baseline - offset;
                        expand(run_x0, y0, run_x1, y0 + size);
                    }
                }
            }

            let font_size = run.font_size();
            let glyph_color = style.brush.0;
            let skip_glyphs =
                glyph_color.is_transparent() || !font_size.is_finite() || font_size <= 0.0;
            if skip_glyphs {
                run_glyph_cursor += glyph_run.glyphs().count();
                continue;
            }

            let font = run.font();
            let font_id = font.data.id();
            let font_bytes = font.data.as_ref();
            let font_index = font.index;
            let coords = run.normalized_coords();
            let synthesis = run.synthesis();
            let fg_srgb = color_to_srgb_u8(glyph_color);

            for glyph in glyph_run.positioned_glyphs() {
                let invisible = run_invisible.get(run_glyph_cursor).copied().unwrap_or(false);
                run_glyph_cursor += 1;
                if invisible || !glyph.x.is_finite() || !glyph.y.is_finite() {
                    continue;
                }
                let Ok(glyph_id) = u16::try_from(glyph.id) else {
                    continue;
                };
                let (gx_floor, subpixel_bin) = quantize_subpixel_x(glyph.x);
                let cached = store.get_or_rasterize(&GlyphRequest {
                    font_id,
                    font_data: font_bytes,
                    font_index,
                    glyph_id,
                    scaled_font_size: font_size,
                    aspect_x: 1.0,
                    subpixel_x_bin: subpixel_bin,
                    coords,
                    synthesis,
                    foreground_srgb: fg_srgb,
                });
                if cached.is_empty() {
                    continue;
                }

                let left = gx_floor.saturating_add(cached.left) as f32;
                let top = (glyph.y.round() as i32).saturating_sub(cached.top) as f32;
                expand(
                    left,
                    top,
                    left + cached.width as f32,
                    top + cached.height as f32,
                );
            }
        }
    }

    let bbox = bbox?;
    let origin_x = (bbox.min_x - LOGICAL_BBOX_PADDING).floor();
    let origin_y = (bbox.min_y - LOGICAL_BBOX_PADDING).floor();
    let end_x = (bbox.max_x + LOGICAL_BBOX_PADDING).ceil();
    let end_y = (bbox.max_y + LOGICAL_BBOX_PADDING).ceil();
    let logical_w = (end_x - origin_x).max(1.0);
    let logical_h = (end_y - origin_y).max(1.0);

    if !(origin_x.is_finite()
        && origin_y.is_finite()
        && logical_w.is_finite()
        && logical_h.is_finite())
    {
        return None;
    }

    Some([origin_x, origin_y, logical_w, logical_h])
}

/// Builds a single scalable `Rgba16Float` [`Paint`] for all visible lines in `layout`.
///
/// Returns `None` when `opacity <= 0.0`, `layout.is_empty()`, or the layout contains no
/// visible glyphs or decorations (e.g., whitespace-only or transparent text).
#[must_use]
pub(crate) fn build_text_paint(
    layout: &TextLayout,
    opacity: f32,
    ctx: &mut Context<'_>,
) -> Option<Paint> {
    let opacity = sanitize_unit(opacity);
    if opacity <= 0.0 || layout.is_empty() {
        return None;
    }

    let store = ctx.get_or_init_resource(GlyphRasterStore::default);
    let [origin_x, origin_y, logical_w, logical_h] = compute_ink_bounds(layout, &store)?;

    let owned_layout = layout.clone();
    let store_for_prepare = Arc::clone(&store);
    let desc = TextureDescriptor::scalable([logical_w, logical_h], wgpu::TextureFormat::Rgba16Float);
    let texture = TextureSource::new(desc, move |mut prep| {
        let [phys_w, phys_h] = prep.target.region.size();
        if phys_w == 0 || phys_h == 0 {
            return Ok(());
        }
        let (_pixel_count, byte_len) =
            preflight_texture_alloc([phys_w, phys_h], prep.gpu.device.limits().max_buffer_size)?;
        let accum = rasterize_layout_to_rgba_f32(
            &owned_layout,
            [origin_x, origin_y],
            [logical_w, logical_h],
            [phys_w, phys_h],
            &store_for_prepare,
        )?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(byte_len)?;
        for px in &accum {
            bytes.extend_from_slice(&premultiplied_linear_f32_to_f16_bytes(*px));
        }
        render_interface::upload_texture(&mut prep.gpu, &prep.target, &bytes)
    })
    .with_output_layout(PrepareOutputLayout::AnyRegion);

    let transform = Matrix4::new_translation(&Vector3::new(origin_x, origin_y, 0.0))
        * Matrix4::new_nonuniform_scaling(&Vector3::new(logical_w, logical_h, 1.0));

    Some(Paint {
        mesh: render_interface::unit_quad(),
        texture,
        transform,
        opacity,
        mask: None,
        reads_backdrop: false,
    })
}

/// Rasterizes all visible glyphs and decorations in `layout` into a premultiplied linear
/// RGBA `f32` buffer of dimensions `phys_size`.
fn rasterize_layout_to_rgba_f32(
    layout: &TextLayout,
    origin: [f32; 2],
    logical_size: [f32; 2],
    phys_size: [u32; 2],
    store: &GlyphRasterStore,
) -> Result<Vec<[f32; 4]>, render_interface::PrepareError> {
    let phys_w = phys_size[0] as usize;
    let phys_h = phys_size[1] as usize;
    let pixel_count = phys_w
        .checked_mul(phys_h)
        .filter(|&n| {
            n.checked_mul(std::mem::size_of::<[f32; 4]>())
                .is_some_and(|b| b <= isize::MAX as usize)
        })
        .ok_or("text texture pixel count overflow")?;
    let mut accum = Vec::new();
    accum.try_reserve_exact(pixel_count)?;
    accum.resize(pixel_count, [0.0_f32; 4]);

    let scale_x = phys_size[0] as f32 / logical_size[0];
    let scale_y = phys_size[1] as f32 / logical_size[1];
    let aspect_x = if scale_y > 0.0 { scale_x / scale_y } else { 1.0 };
    let visible_limit = layout.visible_line_limit();
    let mut run_invisible: Vec<bool> = Vec::new();

    for line in layout.parley_layout().lines().take(visible_limit) {
        let mut prev_run_index: Option<usize> = None;
        let mut run_glyph_cursor: usize = 0;

        for item in line.items() {
            let PositionedLayoutItem::GlyphRun(glyph_run) = item else {
                continue;
            };
            let run = glyph_run.run();
            let run_idx = run.index();
            if prev_run_index != Some(run_idx) {
                prev_run_index = Some(run_idx);
                run_glyph_cursor = 0;
                collect_run_invisible_flags(run, &mut run_invisible);
            }

            let style = glyph_run.style();
            let run_metrics = run.metrics();
            let run_x0 = glyph_run.offset();
            let run_x1 = run_x0 + glyph_run.advance();
            let baseline = glyph_run.baseline();

            // 1. Underline sits beneath glyphs.
            if run_x1 > run_x0
                && let Some(underline) = &style.underline
                && !underline.brush.0.is_transparent()
            {
                let offset = underline.offset.unwrap_or(run_metrics.underline_offset);
                let size = underline.size.unwrap_or(run_metrics.underline_size);
                if offset.is_finite() && size.is_finite() && size > 0.0 {
                    let y0 = baseline - offset;
                    draw_rect_aa(
                        &mut accum,
                        phys_w,
                        phys_h,
                        (run_x0 - origin[0]) * scale_x,
                        (y0 - origin[1]) * scale_y,
                        (run_x1 - origin[0]) * scale_x,
                        (y0 + size - origin[1]) * scale_y,
                        underline.brush.0,
                    );
                }
            }

            // 2. Glyphs.
            let font_size = run.font_size();
            let glyph_color = style.brush.0;
            if !glyph_color.is_transparent() && font_size.is_finite() && font_size > 0.0 {
                let font = run.font();
                let font_id = font.data.id();
                let font_bytes = font.data.as_ref();
                let font_index = font.index;
                let coords = run.normalized_coords();
                let synthesis = run.synthesis();
                let scaled_font_size = font_size * scale_y;
                let premul_color = glyph_color.to_premultiplied_linear_f32();
                let fg_srgb = color_to_srgb_u8(glyph_color);

                for glyph in glyph_run.positioned_glyphs() {
                    let invisible = run_invisible.get(run_glyph_cursor).copied().unwrap_or(false);
                    run_glyph_cursor += 1;
                    if invisible || !glyph.x.is_finite() || !glyph.y.is_finite() {
                        continue;
                    }
                    let Ok(glyph_id) = u16::try_from(glyph.id) else {
                        continue;
                    };
                    let gx = (glyph.x - origin[0]) * scale_x;
                    let gy = (glyph.y - origin[1]) * scale_y;
                    let (gx_floor, subpixel_bin) = quantize_subpixel_x(gx);
                    let cached = store.get_or_rasterize(&GlyphRequest {
                        font_id,
                        font_data: font_bytes,
                        font_index,
                        glyph_id,
                        scaled_font_size,
                        aspect_x,
                        subpixel_x_bin: subpixel_bin,
                        coords,
                        synthesis,
                        foreground_srgb: fg_srgb,
                    });
                    if cached.is_empty() {
                        continue;
                    }
                    let dst_x = gx_floor.saturating_add(cached.left);
                    let dst_y = (gy.round() as i32).saturating_sub(cached.top);
                    composite_glyph(
                        &mut accum,
                        phys_w,
                        phys_h,
                        dst_x,
                        dst_y,
                        &cached,
                        premul_color,
                        glyph_color.a(),
                    );
                }
            } else {
                run_glyph_cursor += glyph_run.glyphs().count();
            }

            // 3. Strikethrough crosses over glyphs.
            if run_x1 > run_x0
                && let Some(strikethrough) = &style.strikethrough
                && !strikethrough.brush.0.is_transparent()
            {
                let offset = strikethrough
                    .offset
                    .unwrap_or(run_metrics.strikethrough_offset);
                let size = strikethrough.size.unwrap_or(run_metrics.strikethrough_size);
                if offset.is_finite() && size.is_finite() && size > 0.0 {
                    let y0 = baseline - offset;
                    draw_rect_aa(
                        &mut accum,
                        phys_w,
                        phys_h,
                        (run_x0 - origin[0]) * scale_x,
                        (y0 - origin[1]) * scale_y,
                        (run_x1 - origin[0]) * scale_x,
                        (y0 + size - origin[1]) * scale_y,
                        strikethrough.brush.0,
                    );
                }
            }
        }
    }

    Ok(accum)
}

#[inline]
fn blend_premul_over(dst: &mut [f32; 4], src: [f32; 4]) {
    let inv = 1.0 - src[3];
    dst[0] = src[0] + dst[0] * inv;
    dst[1] = src[1] + dst[1] * inv;
    dst[2] = src[2] + dst[2] * inv;
    dst[3] = src[3] + dst[3] * inv;
}

/// Draws an axis-aligned rectangle with exact per-pixel analytical box coverage.
#[allow(clippy::too_many_arguments)]
fn draw_rect_aa(
    accum: &mut [[f32; 4]],
    buf_w: usize,
    buf_h: usize,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: Color,
) {
    if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite())
        || x1 <= x0
        || y1 <= y0
    {
        return;
    }

    let ix_start = (x0.floor().max(0.0) as usize).min(buf_w);
    let ix_end = (x1.ceil().max(0.0) as usize).min(buf_w);
    let iy_start = (y0.floor().max(0.0) as usize).min(buf_h);
    let iy_end = (y1.ceil().max(0.0) as usize).min(buf_h);
    if ix_start >= ix_end || iy_start >= iy_end {
        return;
    }

    let base = color.to_premultiplied_linear_f32();
    for iy in iy_start..iy_end {
        let cov_y = (y1.min((iy + 1) as f32) - y0.max(iy as f32)).clamp(0.0, 1.0);
        if cov_y <= 0.0 {
            continue;
        }
        let row_offset = iy * buf_w;
        for ix in ix_start..ix_end {
            let cov_x = (x1.min((ix + 1) as f32) - x0.max(ix as f32)).clamp(0.0, 1.0);
            let cov = cov_x * cov_y;
            if cov <= 0.0 {
                continue;
            }
            blend_premul_over(
                &mut accum[row_offset + ix],
                [base[0] * cov, base[1] * cov, base[2] * cov, base[3] * cov],
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn composite_glyph(
    accum: &mut [[f32; 4]],
    buf_w: usize,
    buf_h: usize,
    dst_x: i32,
    dst_y: i32,
    glyph: &CachedGlyph,
    premul_color: [f32; 4],
    brush_alpha: f32,
) {
    let gw = glyph.width as usize;
    let gh = glyph.height as usize;
    if gw == 0 || gh == 0 || buf_w == 0 || buf_h == 0 {
        return;
    }

    let src_x0 = if dst_x < 0 {
        (-dst_x) as usize
    } else {
        0
    };
    let src_y0 = if dst_y < 0 {
        (-dst_y) as usize
    } else {
        0
    };
    if src_x0 >= gw || src_y0 >= gh {
        return;
    }

    let out_x0 = if dst_x < 0 { 0 } else { dst_x as usize };
    let out_y0 = if dst_y < 0 { 0 } else { dst_y as usize };
    if out_x0 >= buf_w || out_y0 >= buf_h {
        return;
    }

    let copy_w = (gw - src_x0).min(buf_w - out_x0);
    let copy_h = (gh - src_y0).min(buf_h - out_y0);

    match &glyph.content {
        CachedGlyphContent::Empty => {}
        CachedGlyphContent::Mask(alpha_data) => {
            for row in 0..copy_h {
                let sy = src_y0 + row;
                let dy = out_y0 + row;
                let src_row = &alpha_data[sy * gw + src_x0..sy * gw + src_x0 + copy_w];
                let dst_row = &mut accum[dy * buf_w + out_x0..dy * buf_w + out_x0 + copy_w];
                for (dst, &raw_cov) in dst_row.iter_mut().zip(src_row.iter()) {
                    if raw_cov == 0 {
                        continue;
                    }
                    let cov = f32::from(raw_cov) / 255.0;
                    blend_premul_over(
                        dst,
                        [
                            premul_color[0] * cov,
                            premul_color[1] * cov,
                            premul_color[2] * cov,
                            premul_color[3] * cov,
                        ],
                    );
                }
            }
        }
        CachedGlyphContent::ColorPremulSrgb(rgba_data) => {
            // `swash::scale::Source::ColorOutline` outputs premultiplied sRGB RGBA bytes.
            // Unpremultiply in sRGB before decoding to linear light, then re-premultiply once.
            let pixels = rgba_data.as_chunks::<4>().0;
            for row in 0..copy_h {
                let sy = src_y0 + row;
                let dy = out_y0 + row;
                let src_row = &pixels[sy * gw + src_x0..sy * gw + src_x0 + copy_w];
                let dst_row = &mut accum[dy * buf_w + out_x0..dy * buf_w + out_x0 + copy_w];
                for (dst, px) in dst_row.iter_mut().zip(src_row.iter()) {
                    if px[3] == 0 {
                        continue;
                    }
                    let raw_alpha = f32::from(px[3]) / 255.0;
                    let alpha = raw_alpha * brush_alpha;
                    if alpha <= 0.0 {
                        continue;
                    }
                    let inv_raw = 1.0 / raw_alpha;
                    let sr = srgb_to_linear((f32::from(px[0]) / 255.0) * inv_raw) * alpha;
                    let sg = srgb_to_linear((f32::from(px[1]) / 255.0) * inv_raw) * alpha;
                    let sb = srgb_to_linear((f32::from(px[2]) / 255.0) * inv_raw) * alpha;
                    blend_premul_over(dst, [sr, sg, sb, alpha]);
                }
            }
        }
        CachedGlyphContent::ColorStraightSrgb(rgba_data) => {
            let lut = &*SRGB_U8_TO_LINEAR;
            let pixels = rgba_data.as_chunks::<4>().0;
            for row in 0..copy_h {
                let sy = src_y0 + row;
                let dy = out_y0 + row;
                let src_row = &pixels[sy * gw + src_x0..sy * gw + src_x0 + copy_w];
                let dst_row = &mut accum[dy * buf_w + out_x0..dy * buf_w + out_x0 + copy_w];
                for (dst, px) in dst_row.iter_mut().zip(src_row.iter()) {
                    let alpha = (f32::from(px[3]) / 255.0) * brush_alpha;
                    if alpha <= 0.0 {
                        continue;
                    }
                    let sr = lut[usize::from(px[0])] * alpha;
                    let sg = lut[usize::from(px[1])] * alpha;
                    let sb = lut[usize::from(px[2])] * alpha;
                    blend_premul_over(dst, [sr, sg, sb, alpha]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    use matcha_better_tree::context::BuildContext;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::widget::{Children, Dirty, Draw, LayoutEffect, MeasureChildren, View, Widget};
    use render_interface::TextureExtent;

    use super::super::engine::{GenericFamily, TextEngine};
    use super::super::style::{TextAlign, TextStyle};

    fn test_engine() -> TextEngine {
        let font_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../matcha-web/src/assets/NotoSansJP-VF.ttf");
        if let Ok(bytes) = std::fs::read(&font_path) {
            let engine = TextEngine::empty();
            let registered = engine.register_font_bytes(bytes);
            assert!(registered > 0, "must register Noto Sans JP font faces");
            assert!(
                engine.set_generic_family(GenericFamily::SansSerif, "Noto Sans JP"),
                "Noto Sans JP family must bind to SansSerif"
            );
            engine
        } else {
            TextEngine::new()
        }
    }

    fn run_with_context(f: impl FnOnce(&mut Context<'_>) + Send + Sync + 'static) {
        struct ProbeView<F>(Mutex<Option<F>>);
        struct ProbeWidget<F>(std::marker::PhantomData<fn() -> F>);

        impl<F: FnOnce(&mut Context<'_>) + Send + Sync + 'static> View for ProbeView<F> {
            type ChildData = ();

            fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
                if let Some(callback) = self.0.lock().expect("probe lock").take() {
                    callback(ctx.context());
                }
                ProbeWidget(std::marker::PhantomData)
            }
        }

        impl<F: FnOnce(&mut Context<'_>) + Send + Sync + 'static> Widget for ProbeWidget<F> {
            type V = ProbeView<F>;

            fn update(&mut self, _view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
                Dirty::empty()
            }

            fn measure(
                &self,
                _constraints: Constraints,
                _children: MeasureChildren<'_, ()>,
                _ctx: &mut Context<'_>,
            ) -> Measured {
                Measured::default()
            }

            fn layout(
                &mut self,
                _bounds: Bounds,
                _children: Children<'_, ()>,
                _ctx: &mut Context<'_>,
            ) -> LayoutEffect {
                LayoutEffect::Unchanged
            }

            fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
                Draw::default()
            }
        }

        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(
            &ProbeView(Mutex::new(Some(f))),
            FrameEnv::default(),
            &mut services,
        );
    }

    #[test]
    fn build_text_paint_skips_empty_whitespace_transparent_and_zero_opacity() {
        let engine = test_engine();
        run_with_context(move |ctx| {
            let mut empty = engine.shape_plain("", &TextStyle::new());
            empty.break_lines(None, TextAlign::Start, None);
            assert!(build_text_paint(&empty, 1.0, ctx).is_none());

            let mut whitespace = engine.shape_plain("   \t  ", &TextStyle::new());
            whitespace.break_lines(None, TextAlign::Start, None);
            assert!(
                build_text_paint(&whitespace, 1.0, ctx).is_none(),
                "whitespace without decorations must emit no Paint"
            );

            let mut transparent =
                engine.shape_plain("Hidden", &TextStyle::new().color(Color::TRANSPARENT));
            transparent.break_lines(None, TextAlign::Start, None);
            assert!(build_text_paint(&transparent, 1.0, ctx).is_none());

            let mut visible = engine.shape_plain("Visible", &TextStyle::new());
            visible.break_lines(None, TextAlign::Start, None);
            assert!(build_text_paint(&visible, 0.0, ctx).is_none());
            assert!(build_text_paint(&visible, f32::NAN, ctx).is_none());
            assert!(build_text_paint(&visible, -0.5, ctx).is_none());
        });
    }

    #[test]
    fn build_text_paint_produces_scalable_rgba16f_any_region_and_rasterizes_ink() {
        let engine = test_engine();
        run_with_context(move |ctx| {
            let red = Color::rgb(1.0, 0.0, 0.0);
            let style = TextStyle::new()
                .font_size(20.0)
                .color(red)
                .underline(true)
                .strikethrough(true);
            let mut layout = engine.shape_plain("Hello 日本語", &style);
            layout.break_lines(None, TextAlign::Start, None);

            let paint = build_text_paint(&layout, 0.75, ctx)
                .expect("visible decorated text must emit a Paint");
            assert_eq!(paint.opacity, 0.75);
            assert!(paint.mask.is_none());
            assert!(!paint.reads_backdrop);
            assert_eq!(
                paint.texture.output_layout(),
                PrepareOutputLayout::AnyRegion
            );
            assert_eq!(
                paint.texture.descriptor().format,
                wgpu::TextureFormat::Rgba16Float
            );
            let TextureExtent::Scalable([logical_w, logical_h]) = paint.texture.descriptor().size
            else {
                panic!("text texture must use TextureExtent::Scalable");
            };
            assert!(logical_w >= 1.0 && logical_h >= 1.0);

            // Rasterize at 2x physical resolution and verify non-empty red ink.
            let store = GlyphRasterStore::default();
            let [ox, oy, lw, lh] =
                compute_ink_bounds(&layout, &store).expect("ink bounds must exist");
            assert_eq!([lw, lh], [logical_w, logical_h]);

            let phys_w = (lw * 2.0).round() as u32;
            let phys_h = (lh * 2.0).round() as u32;
            let pixels =
                rasterize_layout_to_rgba_f32(&layout, [ox, oy], [lw, lh], [phys_w, phys_h], &store)
                    .expect("rasterization succeeds");
            assert_eq!(pixels.len(), (phys_w * phys_h) as usize);

            let lit_pixels = pixels.iter().filter(|px| px[3] > 0.01).count();
            assert!(lit_pixels > 0, "rasterized text must contain visible ink");
            // Red brush: red channel must dominate green/blue on all lit pixels.
            for px in pixels.iter().filter(|px| px[3] > 0.1) {
                assert!(px[0] > 0.05, "red channel must be lit");
                assert!(px[1] < 1e-4 && px[2] < 1e-4, "green/blue must stay zero");
            }
        });
    }

    #[test]
    fn underlined_whitespace_still_emits_paint() {
        let engine = test_engine();
        run_with_context(move |ctx| {
            let style = TextStyle::new().font_size(16.0).underline(true);
            let mut layout = engine.shape_plain("   ", &style);
            layout.break_lines(None, TextAlign::Start, None);
            assert!(
                build_text_paint(&layout, 1.0, ctx).is_some(),
                "underlined whitespace has visible decoration ink"
            );
        });
    }

    #[test]
    fn glyph_cache_reuses_entries_across_repeated_rasterization() {
        let engine = test_engine();
        let store = GlyphRasterStore::default();
        let mut layout = engine.shape_plain("AAAA", &TextStyle::new().font_size(16.0));
        layout.break_lines(None, TextAlign::Start, None);

        let [ox, oy, lw, lh] = compute_ink_bounds(&layout, &store).expect("ink bounds");
        let _ = rasterize_layout_to_rgba_f32(
            &layout,
            [ox, oy],
            [lw, lh],
            [lw as u32, lh as u32],
            &store,
        )
        .expect("rasterize");

        let cached_count = store
            .inner
            .lock()
            .expect("cache lock")
            .cache
            .len();
        assert!(cached_count > 0 && cached_count <= 4);
    }

    #[test]
    fn preflight_rejects_oversized_upload_and_colr_premul_avoids_double_alpha() {
        // 5000 x 7000 Rgba16Float exceeds a 256 MiB device buffer limit.
        let err = preflight_texture_alloc([5000, 7000], 256 * 1024 * 1024);
        assert!(err.is_err(), "oversized upload must be rejected before allocation");

        // Premultiplied sRGB white at ~50% coverage (128, 128, 128, 128) must composite
        // to linear ~0.502 premultiplied RGB (not ~0.107 from double alpha multiplication).
        let glyph = CachedGlyph {
            left: 0,
            top: 1,
            width: 1,
            height: 1,
            content: CachedGlyphContent::ColorPremulSrgb(Arc::from([128u8, 128, 128, 128])),
        };
        let mut accum = vec![[0.0_f32; 4]; 1];
        composite_glyph(&mut accum, 1, 1, 0, 0, &glyph, [1.0; 4], 1.0);
        assert!(
            (accum[0][0] - (128.0 / 255.0)).abs() < 0.02,
            "expected ~0.5 premultiplied linear RGB, got {:?}",
            accum[0]
        );
        assert!((accum[0][3] - (128.0 / 255.0)).abs() < 0.01);
    }

    #[test]
    fn nonuniform_physical_scale_stretches_glyph_ink_horizontally() {
        let engine = test_engine();
        let store = GlyphRasterStore::default();
        let mut layout = engine.shape_plain("W", &TextStyle::new().font_size(24.0));
        layout.break_lines(None, TextAlign::Start, None);

        let [ox, oy, lw, lh] = compute_ink_bounds(&layout, &store).expect("ink bounds");
        let w1 = lw.ceil() as u32;
        let h1 = lh.ceil() as u32;
        let buf1 = rasterize_layout_to_rgba_f32(&layout, [ox, oy], [lw, lh], [w1, h1], &store)
            .expect("1x1");
        let buf2 =
            rasterize_layout_to_rgba_f32(&layout, [ox, oy], [lw, lh], [w1 * 2, h1], &store)
                .expect("2x1");

        let lit_cols = |buf: &[[f32; 4]], w: usize, h: usize| -> usize {
            (0..w)
                .filter(|&x| (0..h).any(|y| buf[y * w + x][3] > 0.2))
                .count()
        };
        let cols_1x = lit_cols(&buf1, w1 as usize, h1 as usize);
        let cols_2x = lit_cols(&buf2, (w1 * 2) as usize, h1 as usize);
        assert!(
            cols_2x >= cols_1x + cols_1x / 2,
            "2x horizontal scale must stretch glyph bitmap (1x={cols_1x}, 2x={cols_2x})"
        );
    }
}
