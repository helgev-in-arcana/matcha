//! Raster image assets, fit/alignment placement, and leaf image views.
//!
//! `render-interface` composites all textures in premultiplied linear RGBA. Decoded
//! opaque sRGB images are uploaded directly as [`wgpu::TextureFormat::Rgba8UnormSrgb`]
//! (4 B/px, hardware sRGB decode), whereas images containing any translucent pixel
//! (`alpha < 255`) are converted once on CPU into premultiplied linear
//! [`wgpu::TextureFormat::Rgba16Float`] (8 B/px) so GPU linear filtering never suffers
//! from dark-fringe artifacts or 8-bit premultiplication banding.

use std::fmt;
use std::sync::{Arc, LazyLock};

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::{
    Children, Dirty, Draw, HitPolicy, LayoutEffect, MeasureChildren, MouseRay, Paint, View, Widget,
};
use nalgebra::{Matrix4, Vector3};
use render_interface::{PrepareOutputLayout, TextureDescriptor, TextureSource};

use crate::metrics::{Alignment, sanitize_limit};

use super::color::{f32_to_f16, sanitize_unit, srgb_to_linear};
use super::resources::{has_positive_xy, next_visual_id, rect_mask};
use super::visual::{PaintSink, Visual};

static SRGB_U8_TO_LINEAR: LazyLock<[f32; 256]> =
    LazyLock::new(|| std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0)));

/// Error returned when decoding or constructing [`ImageData`].
#[derive(Debug)]
pub enum ImageError {
    /// Underlying decoding failure from the `image` crate.
    Decode(image::ImageError),
    /// Declared image width or height was zero.
    EmptyDimensions,
    /// Provided pixel buffer byte length did not match `width * height * bytes_per_pixel`.
    InvalidBufferLength {
        /// Expected byte count for the given dimensions and texture format.
        expected: usize,
        /// Actual byte count supplied by the caller.
        actual: usize,
    },
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Decode(err) => write!(f, "failed to decode image: {err}"),
            Self::EmptyDimensions => f.write_str("image dimensions must be non-zero"),
            Self::InvalidBufferLength { expected, actual } => {
                write!(
                    f,
                    "invalid image buffer length: expected {expected} bytes, got {actual}"
                )
            }
        }
    }
}

impl std::error::Error for ImageError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode(err) => Some(err),
            Self::EmptyDimensions | Self::InvalidBufferLength { .. } => None,
        }
    }
}

struct ImageDataInner {
    id: u64,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    source: TextureSource,
}

/// Immutable, cheaply cloneable raster image asset ready for GPU upload.
///
/// Cloning shares the underlying pixel data and [`TextureSource`] via `Arc`.
/// Equality compares unique asset identity in `O(1)`.
#[derive(Clone)]
pub struct ImageData(Arc<ImageDataInner>);

impl ImageData {
    /// Decodes an encoded image (PNG, JPEG, WebP, GIF, etc.) from memory.
    ///
    /// Fully opaque images are stored as [`wgpu::TextureFormat::Rgba8UnormSrgb`];
    /// images with any translucent pixel are converted to premultiplied linear
    /// [`wgpu::TextureFormat::Rgba16Float`].
    pub fn from_encoded_bytes(bytes: &[u8]) -> Result<Self, ImageError> {
        let rgba = image::load_from_memory(bytes)
            .map_err(ImageError::Decode)?
            .into_rgba8();
        let (width, height) = rgba.dimensions();
        Self::from_rgba8_srgb(width, height, rgba.into_raw())
    }

    /// Creates an `ImageData` from straight (unpremultiplied) 8-bit sRGB RGBA pixels.
    ///
    /// If every pixel has `alpha == 255`, the raw bytes are uploaded directly as
    /// [`wgpu::TextureFormat::Rgba8UnormSrgb`]. If any pixel has `alpha < 255`, the
    /// pixels are converted into premultiplied linear [`wgpu::TextureFormat::Rgba16Float`].
    pub fn from_rgba8_srgb(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, ImageError> {
        validate_dimensions_and_len(width, height, 4, rgba.len())?;

        if rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255) {
            return Ok(Self::from_validated(
                width,
                height,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                rgba,
            ));
        }

        let lut = &*SRGB_U8_TO_LINEAR;
        let out_len = rgba
            .len()
            .checked_mul(2)
            .filter(|&len| len <= isize::MAX as usize)
            .ok_or(ImageError::InvalidBufferLength {
                expected: usize::MAX,
                actual: rgba.len(),
            })?;
        let mut linear_f16 = Vec::with_capacity(out_len);
        for px in rgba.as_chunks::<4>().0 {
            let alpha = f32::from(px[3]) / 255.0;
            let lr = lut[usize::from(px[0])] * alpha;
            let lg = lut[usize::from(px[1])] * alpha;
            let lb = lut[usize::from(px[2])] * alpha;
            linear_f16.extend_from_slice(&f32_to_f16(lr).to_le_bytes());
            linear_f16.extend_from_slice(&f32_to_f16(lg).to_le_bytes());
            linear_f16.extend_from_slice(&f32_to_f16(lb).to_le_bytes());
            linear_f16.extend_from_slice(&f32_to_f16(alpha).to_le_bytes());
        }

        Ok(Self::from_validated(
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            linear_f16,
        ))
    }

    /// Creates an `ImageData` directly from linear premultiplied 8-bit RGBA pixels
    /// ([`wgpu::TextureFormat::Rgba8Unorm`], 4 bytes per pixel).
    pub fn from_premultiplied_rgba8(
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    ) -> Result<Self, ImageError> {
        validate_dimensions_and_len(width, height, 4, rgba.len())?;
        Ok(Self::from_validated(
            width,
            height,
            wgpu::TextureFormat::Rgba8Unorm,
            rgba,
        ))
    }

    /// Creates an `ImageData` directly from linear premultiplied little-endian IEEE 754
    /// binary16 RGBA bytes ([`wgpu::TextureFormat::Rgba16Float`], 8 bytes per pixel).
    pub fn from_premultiplied_rgba16f(
        width: u32,
        height: u32,
        bytes: Vec<u8>,
    ) -> Result<Self, ImageError> {
        validate_dimensions_and_len(width, height, 8, bytes.len())?;
        Ok(Self::from_validated(
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            bytes,
        ))
    }

    fn from_validated(
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        bytes: Vec<u8>,
    ) -> Self {
        let shared: Arc<[u8]> = Arc::from(bytes);
        let desc = TextureDescriptor::fixed([width, height], format);
        let source = TextureSource::new(desc, move |mut ctx| {
            render_interface::upload_texture(&mut ctx.gpu, &ctx.target, &shared)
        })
        .with_output_layout(PrepareOutputLayout::AnyRegion);
        Self(Arc::new(ImageDataInner {
            id: next_visual_id(),
            width,
            height,
            format,
            source,
        }))
    }

    /// Intrinsic image width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.0.width
    }

    /// Intrinsic image height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.0.height
    }

    /// Intrinsic image dimensions `[width, height]` in pixels.
    #[must_use]
    pub fn size(&self) -> [u32; 2] {
        [self.0.width, self.0.height]
    }

    /// GPU texture format chosen for this image.
    #[must_use]
    pub fn format(&self) -> wgpu::TextureFormat {
        self.0.format
    }

    /// Underlying immutable [`TextureSource`] for scene submission.
    #[must_use]
    pub fn texture_source(&self) -> &TextureSource {
        &self.0.source
    }
}

impl PartialEq for ImageData {
    fn eq(&self, other: &Self) -> bool {
        self.0.id == other.0.id
    }
}

impl Eq for ImageData {}

impl fmt::Debug for ImageData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImageData")
            .field("id", &self.0.id)
            .field("width", &self.0.width)
            .field("height", &self.0.height)
            .field("format", &self.0.format)
            .field("texture_id", &self.0.source.id())
            .finish()
    }
}

fn validate_dimensions_and_len(
    width: u32,
    height: u32,
    bytes_per_pixel: usize,
    actual: usize,
) -> Result<(), ImageError> {
    if width == 0 || height == 0 {
        return Err(ImageError::EmptyDimensions);
    }
    let expected = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .and_then(|px| px.checked_mul(bytes_per_pixel));
    match expected {
        Some(expected) if expected == actual => Ok(()),
        Some(expected) => Err(ImageError::InvalidBufferLength { expected, actual }),
        None => Err(ImageError::InvalidBufferLength {
            expected: usize::MAX,
            actual,
        }),
    }
}

/// How an image scales inside its assigned layout bounds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ContentFit {
    /// Scale uniformly to fit entirely inside bounds while preserving aspect ratio.
    #[default]
    Contain,
    /// Scale uniformly to completely cover bounds while preserving aspect ratio
    /// (overflowing edges are clipped to bounds).
    Cover,
    /// Stretch independently along X and Y to fill bounds exactly.
    Fill,
    /// Like [`Contain`](Self::Contain), but never scales above the image's intrinsic size.
    ScaleDown,
    /// Keep the image at its intrinsic pixel dimensions without scaling
    /// (overflowing edges are clipped to bounds).
    None,
}

/// Declarative raster image [`Visual`] with configurable [`ContentFit`], [`Alignment`],
/// and opacity.
///
/// Can be used either inside a standalone [`Image`] view or as the visual of a
/// [`Surface`](super::Surface) / [`Graphic`](super::Graphic).
#[derive(Debug, Clone, PartialEq)]
pub struct ImageVisual {
    data: ImageData,
    fit: ContentFit,
    alignment: Alignment,
    opacity: f32,
}

impl ImageVisual {
    /// Creates an `ImageVisual` defaulting to [`ContentFit::Contain`],
    /// [`Alignment::CENTER`], and opacity `1.0`.
    #[must_use]
    pub fn new(data: ImageData) -> Self {
        Self {
            data,
            fit: ContentFit::Contain,
            alignment: Alignment::CENTER,
            opacity: 1.0,
        }
    }

    /// Sets how the image scales within its bounds.
    #[must_use]
    pub fn fit(mut self, fit: ContentFit) -> Self {
        self.fit = fit;
        self
    }

    /// Sets how the placed image is aligned inside its bounds.
    #[must_use]
    pub fn alignment(mut self, alignment: Alignment) -> Self {
        self.alignment = alignment;
        self
    }

    /// Sets the visual's opacity, sanitized to `[0.0, 1.0]`.
    #[must_use]
    pub fn opacity(mut self, opacity: f32) -> Self {
        self.opacity = sanitize_unit(opacity);
        self
    }

    /// Returns the underlying [`ImageData`].
    #[must_use]
    pub fn data(&self) -> &ImageData {
        &self.data
    }

    /// Returns the configured [`ContentFit`].
    #[must_use]
    pub const fn content_fit(&self) -> ContentFit {
        self.fit
    }

    /// Returns the configured [`Alignment`].
    #[must_use]
    pub const fn image_alignment(&self) -> Alignment {
        self.alignment
    }

    /// Returns the sanitized opacity in `[0.0, 1.0]`.
    #[must_use]
    pub const fn opacity_value(&self) -> f32 {
        self.opacity
    }

    #[must_use]
    fn compute_placement(&self, bounds: Bounds) -> (f32, f32, f32, f32, bool) {
        let bw = bounds.x;
        let bh = bounds.y;
        let iw = self.data.width() as f32;
        let ih = self.data.height() as f32;

        let (draw_w, draw_h) = match self.fit {
            ContentFit::Contain => {
                let scale = (bw / iw).min(bh / ih);
                (iw * scale, ih * scale)
            }
            ContentFit::Cover => {
                let scale = (bw / iw).max(bh / ih);
                (iw * scale, ih * scale)
            }
            ContentFit::Fill => (bw, bh),
            ContentFit::ScaleDown => {
                let scale = (bw / iw).min(bh / ih).min(1.0);
                (iw * scale, ih * scale)
            }
            ContentFit::None => (iw, ih),
        };

        let [ox, oy] = self.alignment.offset(bounds, Bounds::xy(draw_w, draw_h));
        let overflows = draw_w > bw * (1.0 + 1e-5) || draw_h > bh * (1.0 + 1e-5);
        (ox, oy, draw_w, draw_h, overflows)
    }
}

impl Visual for ImageVisual {
    fn paint(&self, bounds: Bounds, _ctx: &mut Context<'_>, sink: &mut PaintSink<'_>) {
        if !has_positive_xy(bounds) || self.opacity <= 0.0 {
            return;
        }
        let (ox, oy, draw_w, draw_h, overflows) = self.compute_placement(bounds);
        if !draw_w.is_finite() || !draw_h.is_finite() || draw_w <= 0.0 || draw_h <= 0.0 {
            return;
        }
        let transform = Matrix4::new_translation(&Vector3::new(ox, oy, 0.0))
            * Matrix4::new_nonuniform_scaling(&Vector3::new(draw_w, draw_h, 1.0));
        let mask = if overflows { rect_mask(bounds) } else { None };
        sink.push(Paint {
            mesh: render_interface::unit_quad(),
            texture: self.data.texture_source().clone(),
            transform,
            opacity: self.opacity,
            mask,
            reads_backdrop: false,
        });
    }
}

/// Zero-child leaf view displaying a raster [`ImageData`] with intrinsic aspect-preserving
/// measurement.
#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    visual: ImageVisual,
    key: Option<u64>,
    label: Option<String>,
}

impl Image {
    /// Creates an `Image` view defaulting to [`ContentFit::Contain`],
    /// [`Alignment::CENTER`], and opacity `1.0`.
    #[must_use]
    pub fn new(data: ImageData) -> Self {
        Self {
            visual: ImageVisual::new(data),
            key: None,
            label: None,
        }
    }

    /// Sets how the image scales within its assigned bounds.
    #[must_use]
    pub fn fit(mut self, fit: ContentFit) -> Self {
        self.visual = self.visual.fit(fit);
        self
    }

    /// Sets how the image is aligned inside its assigned bounds.
    #[must_use]
    pub fn alignment(mut self, alignment: Alignment) -> Self {
        self.visual = self.visual.alignment(alignment);
        self
    }

    /// Sets the image opacity, sanitized to `[0.0, 1.0]`.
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

impl View for Image {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        ImageWidget {
            visual: self.visual.clone(),
        }
    }
}

struct ImageWidget {
    visual: ImageVisual,
}

impl Widget for ImageWidget {
    type V = Image;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        if self.visual == view.visual {
            return Dirty::empty();
        }
        let layout_changed = self.visual.data().size() != view.visual.data().size()
            || self.visual.content_fit() != view.visual.content_fit();
        self.visual = view.visual.clone();
        if layout_changed {
            Dirty::LAYOUT | Dirty::RENDER
        } else {
            Dirty::RENDER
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
        _ctx: &mut Context<'_>,
    ) -> Measured {
        let iw = self.visual.data().width() as f32;
        let ih = self.visual.data().height() as f32;
        let preferred = if self.visual.content_fit() == ContentFit::None {
            Bounds::xy(iw, ih)
        } else {
            let max_x = sanitize_limit(constraints.max_x());
            let max_y = sanitize_limit(constraints.max_y());
            let s_x = if max_x.is_finite() {
                max_x / iw
            } else {
                f32::INFINITY
            };
            let s_y = if max_y.is_finite() {
                max_y / ih
            } else {
                f32::INFINITY
            };
            let scale = s_x.min(s_y).clamp(0.0, 1.0);
            Bounds::xy(iw * scale, ih * scale)
        };
        Measured::new(
            Bounds::xy(0.0, 0.0),
            preferred,
            Bounds::new(Constraints::UNBOUNDED, Constraints::UNBOUNDED, 0.0),
        )
    }

    fn layout(
        &mut self,
        _bounds: Bounds,
        _children: Children<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        LayoutEffect::Unchanged
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        self.visual.paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        draw
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::metrics::Position;
    use matcha_better_tree::pass::{layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::tree::reconcile::DeclContext;
    use std::error::Error as _;
    use std::io::Cursor;
    use std::sync::Mutex;

    #[test]
    fn image_data_validation_rejects_empty_and_mismatched_lengths() {
        let err_w = ImageData::from_rgba8_srgb(0, 4, vec![]).expect_err("zero width");
        assert!(matches!(err_w, ImageError::EmptyDimensions));
        assert!(err_w.source().is_none());
        assert!(!err_w.to_string().is_empty());

        let err_h = ImageData::from_premultiplied_rgba8(4, 0, vec![]).expect_err("zero height");
        assert!(matches!(err_h, ImageError::EmptyDimensions));

        let err_len = ImageData::from_rgba8_srgb(2, 2, vec![0; 12]).expect_err("short buffer");
        assert!(matches!(
            err_len,
            ImageError::InvalidBufferLength {
                expected: 16,
                actual: 12
            }
        ));
        assert!(err_len.to_string().contains("16"));

        let err_f16 =
            ImageData::from_premultiplied_rgba16f(2, 2, vec![0; 16]).expect_err("short f16");
        assert!(matches!(
            err_f16,
            ImageError::InvalidBufferLength {
                expected: 32,
                actual: 16
            }
        ));
    }

    #[test]
    fn image_data_selects_srgb_for_opaque_and_rgba16f_for_translucent() {
        let opaque = ImageData::from_rgba8_srgb(2, 1, vec![255, 0, 0, 255, 0, 255, 0, 255])
            .expect("opaque");
        assert_eq!(opaque.width(), 2);
        assert_eq!(opaque.height(), 1);
        assert_eq!(opaque.size(), [2, 1]);
        assert_eq!(opaque.format(), wgpu::TextureFormat::Rgba8UnormSrgb);
        assert_eq!(opaque, opaque.clone());

        let opaque_other = ImageData::from_rgba8_srgb(2, 1, vec![255, 0, 0, 255, 0, 255, 0, 255])
            .expect("opaque 2");
        assert_ne!(opaque, opaque_other);

        let translucent = ImageData::from_rgba8_srgb(2, 1, vec![255, 0, 0, 255, 0, 255, 0, 128])
            .expect("translucent");
        assert_eq!(translucent.format(), wgpu::TextureFormat::Rgba16Float);
        assert!(format!("{translucent:?}").contains("ImageData"));

        let premul8 = ImageData::from_premultiplied_rgba8(1, 1, vec![64, 64, 64, 128])
            .expect("premul rgba8");
        assert_eq!(premul8.format(), wgpu::TextureFormat::Rgba8Unorm);

        let premul16 = ImageData::from_premultiplied_rgba16f(1, 1, vec![0; 8])
            .expect("premul rgba16f");
        assert_eq!(premul16.format(), wgpu::TextureFormat::Rgba16Float);
    }

    #[test]
    fn image_data_from_encoded_bytes_decodes_png_and_reports_errors() {
        let mut opaque_png = Vec::new();
        let img = image::RgbaImage::from_fn(2, 2, |_, _| image::Rgba([10, 20, 30, 255]));
        img.write_to(&mut Cursor::new(&mut opaque_png), image::ImageFormat::Png)
            .expect("encode opaque png");
        let decoded_opaque = ImageData::from_encoded_bytes(&opaque_png).expect("decode opaque");
        assert_eq!(decoded_opaque.size(), [2, 2]);
        assert_eq!(decoded_opaque.format(), wgpu::TextureFormat::Rgba8UnormSrgb);

        let mut alpha_png = Vec::new();
        let img = image::RgbaImage::from_fn(3, 1, |x, _| {
            image::Rgba([200, 100, 50, if x == 0 { 128 } else { 255 }])
        });
        img.write_to(&mut Cursor::new(&mut alpha_png), image::ImageFormat::Png)
            .expect("encode alpha png");
        let decoded_alpha = ImageData::from_encoded_bytes(&alpha_png).expect("decode alpha");
        assert_eq!(decoded_alpha.size(), [3, 1]);
        assert_eq!(decoded_alpha.format(), wgpu::TextureFormat::Rgba16Float);

        let invalid = ImageData::from_encoded_bytes(b"not an image").expect_err("invalid bytes");
        assert!(matches!(invalid, ImageError::Decode(_)));
        assert!(invalid.source().is_some());
    }

    #[test]
    fn image_visual_placement_handles_all_fits_and_overflow_mask() {
        let data = ImageData::from_premultiplied_rgba8(200, 100, vec![255; 200 * 100 * 4])
            .expect("image");
        let bounds = Bounds::xy(100.0, 100.0);

        // Contain: 100x50 centered at (0, 25), no overflow.
        let contain = ImageVisual::new(data.clone()).fit(ContentFit::Contain);
        let (ox, oy, dw, dh, ov) = contain.compute_placement(bounds);
        assert_eq!((ox, oy, dw, dh, ov), (0.0, 25.0, 100.0, 50.0, false));

        // Cover: 200x100 centered at (-50, 0), overflows.
        let cover = ImageVisual::new(data.clone()).fit(ContentFit::Cover);
        let (ox, oy, dw, dh, ov) = cover.compute_placement(bounds);
        assert_eq!((ox, oy, dw, dh, ov), (-50.0, 0.0, 200.0, 100.0, true));

        // Cover aligned TOP_LEFT: anchored at (0, 0), still overflows.
        let cover_tl = cover.clone().alignment(Alignment::TOP_LEFT);
        let (ox, oy, dw, dh, ov) = cover_tl.compute_placement(bounds);
        assert_eq!((ox, oy, dw, dh, ov), (0.0, 0.0, 200.0, 100.0, true));

        // Fill: 100x100 at (0, 0), no overflow.
        let fill = ImageVisual::new(data.clone()).fit(ContentFit::Fill);
        let (ox, oy, dw, dh, ov) = fill.compute_placement(bounds);
        assert_eq!((ox, oy, dw, dh, ov), (0.0, 0.0, 100.0, 100.0, false));

        // ScaleDown inside larger bounds (400x400): stays at intrinsic 200x100, centered at (100, 150).
        let scale_down = ImageVisual::new(data.clone()).fit(ContentFit::ScaleDown);
        let (ox, oy, dw, dh, ov) = scale_down.compute_placement(Bounds::xy(400.0, 400.0));
        assert_eq!((ox, oy, dw, dh, ov), (100.0, 150.0, 200.0, 100.0, false));

        // None inside smaller bounds (100x100): stays at 200x100, overflows.
        let none_fit = ImageVisual::new(data).fit(ContentFit::None);
        let (ox, oy, dw, dh, ov) = none_fit.compute_placement(bounds);
        assert_eq!((ox, oy, dw, dh, ov), (-50.0, 0.0, 200.0, 100.0, true));

        // Verify Cover emits an object with a clip mask in render pass.
        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        let view = Image::new(cover.data().clone()).fit(ContentFit::Cover);
        tree.update(&view, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render cover");
        assert_eq!(scene.phases[0].objects.len(), 1);
        assert!(scene.phases[0].objects[0].mask.is_some());
        assert_eq!(scene.pixel_masks.len(), 1);
    }

    #[test]
    fn image_visual_skips_zero_bounds_and_zero_opacity() {
        let data = ImageData::from_premultiplied_rgba8(4, 4, vec![255; 4 * 4 * 4]).expect("img");
        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();

        let zero_opacity = Image::new(data.clone()).opacity(0.0);
        tree.update(&zero_opacity, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(40.0, 40.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render");
        assert!(scene.phases[0].objects.is_empty());

        let nan_opacity = ImageVisual::new(data.clone()).opacity(f32::NAN);
        assert_eq!(nan_opacity.opacity_value(), 0.0);

        let visible = Image::new(data).opacity(0.5);
        tree.update(&visible, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(0.0, 40.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render");
        assert!(scene.phases[0].objects.is_empty());
    }

    #[test]
    fn image_measure_preserves_aspect_ratio_and_handles_content_fit_none() {
        struct MeasureHost {
            constraints: Constraints,
            recorded: Arc<Mutex<Vec<Measured>>>,
            child: Image,
        }

        impl View for MeasureHost {
            type ChildData = ();

            fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
                MeasureHostWidget {
                    constraints: self.constraints,
                    recorded: Arc::clone(&self.recorded),
                }
            }

            fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
                children.child(&self.child);
            }
        }

        struct MeasureHostWidget {
            constraints: Constraints,
            recorded: Arc<Mutex<Vec<Measured>>>,
        }

        impl Widget for MeasureHostWidget {
            type V = MeasureHost;

            fn update(&mut self, view: &Self::V, _: &mut Context<'_>) -> Dirty {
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
                    self.recorded.lock().expect("lock").push(m);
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

        let data =
            ImageData::from_premultiplied_rgba8(200, 100, vec![255; 200 * 100 * 4]).expect("img");
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();

        let cases = [
            // Finite width, unbounded height -> scales down preserving 2:1 aspect ratio.
            (
                Constraints::new([0.0, 100.0], [0.0, Constraints::UNBOUNDED], [0.0, 0.0]),
                ContentFit::Contain,
                Bounds::xy(100.0, 50.0),
            ),
            // Larger constraints than intrinsic -> caps at intrinsic 200x100.
            (
                Constraints::from_max_size([400.0, 400.0]),
                ContentFit::Contain,
                Bounds::xy(200.0, 100.0),
            ),
            // Tight height -> 50x25.
            (
                Constraints::from_max_size([100.0, 25.0]),
                ContentFit::Contain,
                Bounds::xy(50.0, 25.0),
            ),
            // NaN constraint -> 0x0.
            (
                Constraints::from_max_size([f32::NAN, 100.0]),
                ContentFit::Contain,
                Bounds::xy(0.0, 0.0),
            ),
            // ContentFit::None reports intrinsic size regardless of constraints.
            (
                Constraints::from_max_size([50.0, 50.0]),
                ContentFit::None,
                Bounds::xy(200.0, 100.0),
            ),
        ];

        for (constraints, fit, expected_pref) in cases {
            recorded.lock().expect("lock").clear();
            let host = MeasureHost {
                constraints,
                recorded: Arc::clone(&recorded),
                child: Image::new(data.clone()).fit(fit),
            };
            tree.update(&host, env, &mut services);
            let _ = poll::poll(&mut tree, env, &mut services);
            layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
            let m = recorded.lock().expect("lock")[0];
            assert_eq!(m.min, Bounds::xy(0.0, 0.0));
            assert_eq!(m.preferred, expected_pref);
            assert_eq!(
                m.max,
                Bounds::new(Constraints::UNBOUNDED, Constraints::UNBOUNDED, 0.0)
            );
        }
    }

    #[test]
    fn image_update_returns_expected_dirty_flags_and_metadata() {
        struct LayoutSpy {
            layouts: Arc<Mutex<usize>>,
            child: Image,
        }

        impl View for LayoutSpy {
            type ChildData = ();

            fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
                LayoutSpyWidget {
                    layouts: Arc::clone(&self.layouts),
                }
            }

            fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
                children.child(&self.child);
            }
        }

        struct LayoutSpyWidget {
            layouts: Arc<Mutex<usize>>,
        }

        impl Widget for LayoutSpyWidget {
            type V = LayoutSpy;

            fn update(&mut self, _: &Self::V, _: &mut Context<'_>) -> Dirty {
                Dirty::empty()
            }

            fn measure(
                &self,
                constraints: Constraints,
                mut children: MeasureChildren<'_, ()>,
                ctx: &mut Context<'_>,
            ) -> Measured {
                let mut out = Measured::default();
                children.for_each(|_, mut child| {
                    out = child.measure(constraints, ctx);
                });
                out
            }

            fn layout(
                &mut self,
                bounds: Bounds,
                mut children: Children<'_, ()>,
                ctx: &mut Context<'_>,
            ) -> LayoutEffect {
                *self.layouts.lock().expect("lock") += 1;
                children.for_each(|_, mut child| {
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

        let d1 = ImageData::from_premultiplied_rgba8(10, 10, vec![255; 10 * 10 * 4]).expect("d1");
        let d1_same_size =
            ImageData::from_premultiplied_rgba8(10, 10, vec![128; 10 * 10 * 4]).expect("d1b");
        let d2_diff_size =
            ImageData::from_premultiplied_rgba8(20, 10, vec![255; 20 * 10 * 4]).expect("d2");

        let v = Image::new(d1.clone()).key(5).label("hero-img");
        assert_eq!(View::key(&v), Some(5));
        assert_eq!(View::label(&v), Some("hero-img"));

        let layouts = Arc::new(Mutex::new(0));
        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        let bounds = Bounds::xy(100.0, 50.0);

        let wrap = |child: Image| LayoutSpy {
            layouts: Arc::clone(&layouts),
            child,
        };

        tree.update(&wrap(v.clone()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let scene0 = render::render(&mut tree, env, &mut services).expect("render 0");
        assert_eq!(*layouts.lock().expect("lock"), 1);
        let tex0 = scene0.phases[0].objects[0].texture;
        assert_eq!(
            scene0
                .resources
                .texture(tex0)
                .expect("tex0 registered")
                .descriptor()
                .size,
            render_interface::TextureExtent::Fixed([10, 10])
        );

        // Unchanged -> no layout invalidation and managed TextureId stays stable.
        tree.update(&wrap(v), env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let scene_unchanged =
            render::render(&mut tree, env, &mut services).expect("render unchanged");
        assert_eq!(*layouts.lock().expect("lock"), 1);
        assert_eq!(scene_unchanged.phases[0].objects[0].texture, tex0);

        // Same-size ImageData swap -> Dirty::RENDER only (no layout re-run, managed TextureId changes).
        tree.update(
            &wrap(Image::new(d1_same_size.clone()).key(5)),
            env,
            &mut services,
        );
        layout::layout(&mut tree, bounds, env, &mut services);
        let scene1 = render::render(&mut tree, env, &mut services).expect("render 1");
        assert_eq!(*layouts.lock().expect("lock"), 1);
        let tex1 = scene1.phases[0].objects[0].texture;
        assert_ne!(tex1, tex0);
        assert_eq!(
            scene1
                .resources
                .texture(tex1)
                .expect("tex1 registered")
                .descriptor()
                .size,
            render_interface::TextureExtent::Fixed([10, 10])
        );

        // Alignment and opacity changes -> Dirty::RENDER only.
        tree.update(
            &wrap(
                Image::new(d1_same_size.clone())
                    .alignment(Alignment::TOP_LEFT)
                    .opacity(0.5)
                    .key(5),
            ),
            env,
            &mut services,
        );
        layout::layout(&mut tree, bounds, env, &mut services);
        let scene2 = render::render(&mut tree, env, &mut services).expect("render 2");
        assert_eq!(*layouts.lock().expect("lock"), 1);
        assert_eq!(scene2.phases[0].objects[0].opacity, 0.5);

        // Fit change -> Dirty::LAYOUT | Dirty::RENDER.
        tree.update(
            &wrap(
                Image::new(d1_same_size)
                    .fit(ContentFit::Cover)
                    .alignment(Alignment::TOP_LEFT)
                    .opacity(0.5)
                    .key(5),
            ),
            env,
            &mut services,
        );
        layout::layout(&mut tree, bounds, env, &mut services);
        assert_eq!(*layouts.lock().expect("lock"), 2);

        // Size change -> Dirty::LAYOUT | Dirty::RENDER, updated TextureId & [20, 10] descriptor.
        tree.update(
            &wrap(
                Image::new(d2_diff_size)
                    .fit(ContentFit::Cover)
                    .alignment(Alignment::TOP_LEFT)
                    .opacity(0.5)
                    .key(5),
            ),
            env,
            &mut services,
        );
        layout::layout(&mut tree, bounds, env, &mut services);
        let scene3 = render::render(&mut tree, env, &mut services).expect("render 3");
        assert_eq!(*layouts.lock().expect("lock"), 3);
        let tex3 = scene3.phases[0].objects[0].texture;
        assert_ne!(tex3, tex1);
        assert_eq!(
            scene3
                .resources
                .texture(tex3)
                .expect("tex3 registered")
                .descriptor()
                .size,
            render_interface::TextureExtent::Fixed([20, 10])
        );
    }

    #[test]
    fn cover_overflow_mask_triggers_on_tiny_bounds_using_relative_tolerance() {
        let square = ImageData::from_premultiplied_rgba8(10, 10, vec![255; 10 * 10 * 4])
            .expect("square image");
        let vis = ImageVisual::new(square).fit(ContentFit::Cover);
        let (_, _, draw_w, draw_h, overflows) =
            vis.compute_placement(Bounds::xy(0.000_04, 0.000_1));
        assert!(draw_w > 0.000_04);
        assert!((draw_h - 0.000_1).abs() < 1e-7);
        assert!(overflows, "Cover must clip overflow even at tiny scales");
    }
}
