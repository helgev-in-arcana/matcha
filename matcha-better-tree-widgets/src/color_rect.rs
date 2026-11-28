//! Fixed-size rectangular fill with optional square borders.

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::sizing::Sizing;
use matcha_better_tree::widget::{
    Children, Draw, InputResult, LayoutResult, MeasureChildren, MouseRay, UpdateResult, View,
    Widget,
};
use matcha_window::event::device_event::DeviceEvent;
use render_interface::{
    PrepareOutputLayout, RegionRenderPassDescriptor, TextureDescriptor, TextureSource,
};

use crate::{Sides, fixed_bounds, quad};

/// A non-interactive solid rectangle. Requested dimensions and border widths are in logical
/// pixels. The fill covers its allocated box and the border is drawn over the fill.
pub struct ColorRect {
    key: Option<u64>,
    rect: RectWidget,
}

impl ColorRect {
    /// Create an opaque white rectangle.
    pub fn new(width: f32, height: f32) -> Self {
        Self {
            key: None,
            rect: RectWidget {
                size: [width, height],
                fill: [1.0; 4],
                border: Sides::default(),
                border_color: [0.0; 4],
                sizing: Sizing::default(),
            },
        }
    }

    crate::sizing_builders!(rect.sizing);

    /// Set the fill as straight linear RGBA in the range 0 to 1.
    pub fn color(mut self, rgba: [f32; 4]) -> Self {
        self.rect.fill = rgba;
        self
    }

    /// Draw the specified side widths in straight linear RGBA.
    pub fn border(mut self, widths: Sides, rgba: [f32; 4]) -> Self {
        self.rect.border = widths;
        self.rect.border_color = rgba;
        self
    }

    pub fn with_key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }
}

impl View for ColorRect {
    type ChildData = ();

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _: &mut BuildContext) -> impl Widget<V = Self> {
        self.rect
    }
}

#[derive(Clone, Copy)]
struct RectWidget {
    size: [f32; 2],
    fill: [f32; 4],
    border: Sides,
    border_color: [f32; 4],
    sizing: Sizing,
}

impl Widget for RectWidget {
    type V = ColorRect;

    fn update(&mut self, view: &ColorRect, _: &mut Context) -> UpdateResult {
        let next = view.rect;
        let mut flags = UpdateResult::empty();
        if self.size != next.size || self.sizing != next.sizing {
            flags |= UpdateResult::LAYOUT;
        }
        if self.fill != next.fill
            || self.border != next.border
            || self.border_color != next.border_color
        {
            flags |= UpdateResult::RENDER;
        }
        *self = next;
        flags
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

    fn measure(&self, c: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
        let inner = self.sizing.content_constraints(c);
        let content = fixed_bounds(self.size, inner);
        self.sizing.measured(c, Measured::exact(content))
    }

    fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutResult {
        LayoutResult::Unchanged
    }

    fn render(&self, bounds: Bounds, _: &mut Context) -> Draw {
        let (width, height) = (bounds.x, bounds.y);
        let mut draw = Draw::default();
        if !(width.is_finite() && width >= 0.5 && height.is_finite() && height >= 0.5) {
            return draw;
        }
        if self.fill[3] > 0.0 {
            draw.color
                .push(quad(solid(self.fill), [0.0; 2], [width, height]));
        }
        if self.border == Sides::default() || self.border_color[3] <= 0.0 {
            return draw;
        }
        // Partition the allocated box so overlapping sides do not accumulate alpha.
        let top = self.border.top.clamp(0.0, height);
        let bottom = self.border.bottom.clamp(0.0, height - top);
        let left = self.border.left.clamp(0.0, width);
        let right = self.border.right.clamp(0.0, width - left);
        let middle = height - top - bottom;
        let tint = solid(self.border_color);
        for (offset, size) in [
            ([0.0, 0.0], [width, top]),
            ([0.0, height - bottom], [width, bottom]),
            ([0.0, top], [left, middle]),
            ([width - right, top], [right, middle]),
        ] {
            if size[0] > 0.0 && size[1] > 0.0 {
                draw.color.push(quad(tint.clone(), offset, size));
            }
        }
        draw
    }
}

fn solid([red, green, blue, alpha]: [f32; 4]) -> TextureSource {
    let mut desc = TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8UnormSrgb);
    desc.usages = wgpu::TextureUsages::RENDER_ATTACHMENT;
    // The sRGB attachment encodes the RGB components after this linear premultiplication.
    let alpha = alpha.clamp(0.0, 1.0);
    let color = wgpu::Color {
        r: (red * alpha).into(),
        g: (green * alpha).into(),
        b: (blue * alpha).into(),
        a: alpha.into(),
    };
    TextureSource::new(desc, move |mut ctx| {
        let _pass = ctx.target.region.begin_render_pass(
            &mut ctx.gpu,
            RegionRenderPassDescriptor {
                load: wgpu::LoadOp::Clear(color),
                ..Default::default()
            },
        )?;
        Ok(())
    })
    .with_output_layout(PrepareOutputLayout::AnyRegion)
}
