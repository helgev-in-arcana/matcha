//! A fixed-size image decoded from in-memory bytes.

use std::sync::{Arc, OnceLock};

use ::image::{DynamicImage, RgbaImage, imageops::FilterType};
use matcha_better_tree::{
    context::{BuildContext, Context},
    metrics::{Bounds, Constraints, Measured},
    sizing::Sizing,
    widget::{
        Children, Draw, InputResult, LayoutResult, MeasureChildren, MouseRay, UpdateResult, View,
        Widget,
    },
};
use matcha_window::event::device_event::DeviceEvent;
use render_interface::{PrepareOutputLayout, TextureDescriptor, TextureSource, upload_texture};

use crate::{fixed_bounds, quad};

/// How an image fits the box assigned by its parent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ObjectFit {
    /// Preserve the aspect ratio and center the entire image.
    #[default]
    Contain,
    /// Stretch the image to both dimensions of the box.
    Fill,
    /// Preserve the aspect ratio and crop the excess around the center.
    Cover,
    /// Like `Contain`, keeping the original size when it already fits.
    ScaleDown,
}

impl ObjectFit {
    fn size(self, image: &DynamicImage, bounds: Bounds) -> [f32; 2] {
        match self {
            Self::Fill | Self::Cover => [bounds.x, bounds.y],
            Self::Contain | Self::ScaleDown => {
                let (w, h) = (image.width() as f32, image.height() as f32);
                let scale = (bounds.x / w).min(bounds.y / h);
                let scale = if self == Self::ScaleDown {
                    scale.min(1.0)
                } else {
                    scale
                };
                [(w * scale).min(bounds.x), (h * scale).min(bounds.y)]
            }
        }
    }

    fn resize(self, image: &DynamicImage, width: u32, height: u32) -> RgbaImage {
        if image.width() == width && image.height() == height {
            return image.to_rgba8();
        }
        let filter = FilterType::Triangle;
        match self {
            Self::Cover => image.resize_to_fill(width, height, filter),
            _ => image.resize_exact(width, height, filter),
        }
        .into_rgba8()
    }
}

/// A decorative image with a preferred size in logical pixels. Reuse the same
/// byte allocation across declarations to retain the decoded image.
pub struct Image {
    bytes: Arc<[u8]>,
    size: [f32; 2],
    fit: ObjectFit,
    sizing: Sizing,
    key: Option<u64>,
}

impl Image {
    pub fn from_bytes(bytes: Arc<[u8]>, width: f32, height: f32) -> Self {
        Self {
            bytes,
            size: [width, height],
            fit: ObjectFit::default(),
            sizing: Sizing::default(),
            key: None,
        }
    }

    crate::sizing_builders!();

    pub fn fit(mut self, fit: ObjectFit) -> Self {
        self.fit = fit;
        self
    }

    pub fn with_key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }
}

impl View for Image {
    type ChildData = ();

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _: &mut BuildContext) -> impl Widget<V = Self> {
        ImageWidget {
            bytes: Arc::clone(&self.bytes),
            size: self.size,
            fit: self.fit,
            sizing: self.sizing,
            decoded: OnceLock::new(),
        }
    }
}

struct ImageWidget {
    bytes: Arc<[u8]>,
    size: [f32; 2],
    fit: ObjectFit,
    sizing: Sizing,
    // Cache decoding (including failure) across changes to layout and fit.
    decoded: OnceLock<Option<DynamicImage>>,
}

impl Widget for ImageWidget {
    type V = Image;

    fn update(&mut self, view: &Image, _: &mut Context) -> UpdateResult {
        let mut update = UpdateResult::empty();
        if !Arc::ptr_eq(&self.bytes, &view.bytes) {
            self.bytes = Arc::clone(&view.bytes);
            self.decoded.take();
            update |= UpdateResult::RENDER;
        }
        if self.fit != view.fit {
            self.fit = view.fit;
            update |= UpdateResult::RENDER;
        }
        if self.size != view.size || self.sizing != view.sizing {
            self.size = view.size;
            self.sizing = view.sizing;
            update |= UpdateResult::LAYOUT;
        }
        update
    }

    fn sizing(&self) -> Sizing {
        self.sizing
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
        InputResult::default()
    }

    fn hit_test(&self, _: Bounds, _: MouseRay, _: &mut Context) -> bool {
        false
    }

    fn measure(
        &self,
        constraints: Constraints,
        _: MeasureChildren<'_>,
        _: &mut Context,
    ) -> Measured {
        let inner = self.sizing.content_constraints(constraints);
        let content = fixed_bounds(self.size, inner);
        self.sizing.measured(constraints, Measured::exact(content))
    }

    fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutResult {
        LayoutResult::Unchanged
    }

    fn render(&self, bounds: Bounds, _: &mut Context) -> Draw {
        let mut draw = Draw::default();
        if !(bounds.x.is_finite() && bounds.x > 0.0 && bounds.y.is_finite() && bounds.y > 0.0) {
            return draw;
        }
        let decoded = self.decoded.get_or_init(|| {
            ::image::load_from_memory(&self.bytes)
                .inspect_err(|err| {
                    log::error!("Image decode failed: {err}");
                })
                .ok()
        });
        let Some(decoded) = decoded else { return draw };
        // Keep the quad's aspect ratio at fractional bounds. Only the texture needs whole pixels.
        let size = self.fit.size(decoded, bounds);
        let fitted = self
            .fit
            .resize(decoded, size[0].ceil() as u32, size[1].ceil() as u32);
        let (w, h) = fitted.dimensions();
        let offset = [(bounds.x - size[0]) * 0.5, (bounds.y - size[1]) * 0.5];
        let mut bytes = fitted.into_raw();
        premultiply_srgb(&mut bytes);
        let texture = TextureSource::new(
            TextureDescriptor::fixed([w, h], wgpu::TextureFormat::Rgba8UnormSrgb),
            move |mut ctx| upload_texture(&mut ctx.gpu, &ctx.target, &bytes),
        )
        .with_output_layout(PrepareOutputLayout::AnyRegion);
        draw.color.push(quad(texture, offset, size));
        draw
    }
}

// Textures carry sRGB bytes; source-over blending expects premultiplied linear RGB.
fn premultiply_srgb(bytes: &mut [u8]) {
    for pixel in bytes.as_chunks_mut::<4>().0 {
        let alpha = pixel[3];
        if alpha == 255 {
            continue;
        }
        for channel in &mut pixel[..3] {
            let encoded = f32::from(*channel) / 255.0;
            let linear = if encoded <= 0.04045 {
                encoded / 12.92
            } else {
                ((encoded + 0.055) / 1.055).powf(2.4)
            };
            let premultiplied = linear * (f32::from(alpha) / 255.0);
            let encoded = if premultiplied <= 0.0031308 {
                premultiplied * 12.92
            } else {
                1.055 * premultiplied.powf(1.0 / 2.4) - 0.055
            };
            *channel = (encoded * 255.0).round() as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cover_crops_the_center_and_scale_down_shrinks_an_oversized_image() {
        let center = ::image::Rgba([0, 255, 0, 255]);
        let image = DynamicImage::from(RgbaImage::from_fn(6, 2, |x, _| {
            if (2..4).contains(&x) {
                center
            } else {
                ::image::Rgba([255, 0, 0, 255])
            }
        }));
        assert!(
            ObjectFit::Cover
                .resize(&image, 2, 2)
                .pixels()
                .all(|p| *p == center)
        );
        assert_ne!(
            ObjectFit::Fill.resize(&image, 2, 2).get_pixel(0, 0),
            &center
        );
        let bounds = Bounds {
            x: 3.75,
            y: 3.0,
            z: 0.0,
        };
        assert_eq!(ObjectFit::ScaleDown.size(&image, bounds), [3.75, 1.25]);
        assert_eq!(ObjectFit::Contain.size(&image, bounds), [3.75, 1.25]);
    }

    #[test]
    fn translucent_pixels_are_premultiplied_in_linear_space() {
        let mut bytes = [128, 64, 32, 128, 85, 200, 40, 0, 88, 64, 32, 255];
        premultiply_srgb(&mut bytes);
        assert_eq!(bytes, [93, 45, 21, 128, 0, 0, 0, 0, 88, 64, 32, 255]);
    }
}
