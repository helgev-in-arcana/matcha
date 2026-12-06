//! Internal GPU resource factories and bounded `Context`-scoped caches.
//!
//! `render-interface` caches GPU allocations by immutable content ID (`TextureId`, `MaskId`,
//! `MeshId`). Centralizing solid-color, gradient-LUT, coverage-mask, and triangle-mesh
//! synthesis here lets all `model` primitives reuse stable IDs across frames while bounding
//! CPU cache growth for animated colors and gradients.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::Bounds;
use matcha_better_tree::widget::Mask;
use nalgebra::{Matrix4, Vector3};
use render_interface::{
    MaskDescriptor, MaskSource, MeshDescriptor, MeshSource, PrepareOutputLayout,
    TextureDescriptor, TextureSource, Vertex,
};

use super::color::{Color, premultiplied_linear_f32_to_f16_bytes};
use super::paint::LinearGradient;

const SOLID_COLOR_CACHE_LIMIT: usize = 4096;
const GRADIENT_LUT_WIDTH: usize = 256;
const GRADIENT_LUT_CACHE_LIMIT: usize = 256;

static SOLID_MASK: LazyLock<MaskSource> = LazyLock::new(|| {
    MaskSource::new(
        MaskDescriptor::fixed([1, 1], wgpu::TextureFormat::R8Unorm),
        |mut ctx| render_interface::upload_texture(&mut ctx.gpu, &ctx.target, &[255u8]),
    )
    .with_output_layout(PrepareOutputLayout::AnyRegion)
});

static ZERO_MASK: LazyLock<MaskSource> = LazyLock::new(|| {
    MaskSource::new(
        MaskDescriptor::fixed([1, 1], wgpu::TextureFormat::R8Unorm),
        |mut ctx| render_interface::upload_texture(&mut ctx.gpu, &ctx.target, &[0u8]),
    )
    .with_output_layout(PrepareOutputLayout::AnyRegion)
});

static NEXT_VISUAL_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Default)]
struct SolidColorCache {
    entries: Mutex<HashMap<[u16; 4], TextureSource>>,
}

type GradientLutKey = Vec<[u32; 5]>;

#[derive(Default)]
struct GradientLutCache {
    entries: Mutex<HashMap<GradientLutKey, TextureSource>>,
}

/// Returns `true` when `bounds` has finite, strictly positive X and Y dimensions.
#[inline]
#[must_use]
pub(crate) fn has_positive_xy(bounds: Bounds) -> bool {
    bounds.x.is_finite() && bounds.y.is_finite() && bounds.x > 0.0 && bounds.y > 0.0
}

/// Returns the shared 1x1 full-coverage (`255`) `R8Unorm` mask source.
#[must_use]
pub(crate) fn solid_mask_source() -> MaskSource {
    SOLID_MASK.clone()
}

/// Returns a valid zero-coverage [`Mask`] so an explicit clip with zero area still hides
/// overflowing descendants instead of falling back to "unclipped".
#[must_use]
pub(crate) fn empty_clip_mask() -> Mask {
    Mask {
        mesh: render_interface::unit_quad(),
        mask: ZERO_MASK.clone(),
        transform: Matrix4::identity(),
    }
}

/// Builds an axis-aligned rectangular clip [`Mask`] covering `[0, bounds.x] x [0, bounds.y]`.
///
/// Returns `None` when `bounds` does not have finite positive X/Y dimensions.
#[must_use]
pub(crate) fn rect_mask(bounds: Bounds) -> Option<Mask> {
    if !has_positive_xy(bounds) {
        return None;
    }
    Some(Mask {
        mesh: render_interface::unit_quad(),
        mask: solid_mask_source(),
        transform: Matrix4::new_nonuniform_scaling(&Vector3::new(bounds.x, bounds.y, 1.0)),
    })
}

/// Returns a cached 1x1 `Rgba16Float` premultiplied-linear texture for `color`.
///
/// Cache capacity is bounded so continuously animated colors cannot grow memory without limit.
#[must_use]
pub(crate) fn solid_texture(color: Color, ctx: &mut Context<'_>) -> TextureSource {
    let key = color.to_premultiplied_linear_f16_bits();
    let cache = ctx.get_or_init_resource(SolidColorCache::default);
    let mut entries = cache
        .entries
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(existing) = entries.get(&key) {
        return existing.clone();
    }
    if entries.len() >= SOLID_COLOR_CACHE_LIMIT {
        entries.clear();
    }
    let bytes = f16_bits_to_le_bytes(key);
    let source = TextureSource::new(
        TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba16Float),
        move |mut ctx| render_interface::upload_texture(&mut ctx.gpu, &ctx.target, &bytes),
    )
    .with_output_layout(PrepareOutputLayout::AnyRegion);
    entries.insert(key, source.clone());
    source
}

/// Returns a cached 256x1 `Rgba16Float` premultiplied-linear lookup texture for `gradient`.
///
/// Keyed by canonicalized stop data only (independent of `start`/`end` direction), so
/// gradients sharing stops reuse a single GPU texture across orientations.
#[must_use]
pub(crate) fn gradient_lut_texture(
    gradient: &LinearGradient,
    ctx: &mut Context<'_>,
) -> TextureSource {
    let key: GradientLutKey = gradient
        .stops()
        .iter()
        .map(|stop| {
            let c = stop.color();
            [
                stop.offset().to_bits(),
                c.r().to_bits(),
                c.g().to_bits(),
                c.b().to_bits(),
                c.a().to_bits(),
            ]
        })
        .collect();

    let cache = ctx.get_or_init_resource(GradientLutCache::default);
    let mut entries = cache
        .entries
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(existing) = entries.get(&key) {
        return existing.clone();
    }
    if entries.len() >= GRADIENT_LUT_CACHE_LIMIT {
        entries.clear();
    }

    let mut bytes = Vec::with_capacity(GRADIENT_LUT_WIDTH * 8);
    let denom = (GRADIENT_LUT_WIDTH - 1) as f32;
    for i in 0..GRADIENT_LUT_WIDTH {
        let t = (i as f32) / denom;
        let rgba = gradient.sample_premultiplied_linear(t);
        bytes.extend_from_slice(&premultiplied_linear_f32_to_f16_bytes(rgba));
    }
    let data: Arc<[u8]> = Arc::from(bytes);

    let source = TextureSource::new(
        TextureDescriptor::fixed(
            [GRADIENT_LUT_WIDTH as u32, 1],
            wgpu::TextureFormat::Rgba16Float,
        ),
        move |mut ctx| render_interface::upload_texture(&mut ctx.gpu, &ctx.target, &data),
    )
    .with_output_layout(PrepareOutputLayout::AnyRegion);
    entries.insert(key, source.clone());
    source
}

/// Validates a CPU triangle mesh and wraps it in an immutable [`MeshSource`].
///
/// Returns `None` if `vertices` is empty, counts overflow `u32`, triangle counts are not
/// multiples of 3, or any index exceeds `vertices.len()`.
#[must_use]
pub(crate) fn mesh_from_triangles(
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    bounds: Option<[[f32; 3]; 2]>,
    non_overlapping: bool,
) -> Option<MeshSource> {
    if vertices.is_empty() {
        return None;
    }
    let vertex_count = u32::try_from(vertices.len()).ok()?;
    let index_count = u32::try_from(indices.len()).ok()?;

    if index_count == 0 {
        if !vertex_count.is_multiple_of(3) {
            return None;
        }
    } else {
        if !index_count.is_multiple_of(3) {
            return None;
        }
        if indices.iter().any(|&idx| idx >= vertex_count) {
            return None;
        }
    }

    let mut desc = MeshDescriptor::triangles(vertex_count, index_count);
    desc.bounds = bounds;
    desc.non_overlapping = non_overlapping;

    let vertices: Arc<[Vertex]> = Arc::from(vertices);
    let indices: Arc<[u32]> = Arc::from(indices);

    Some(
        MeshSource::new(desc, move |mut ctx| {
            render_interface::upload_buffer(
                &mut ctx.gpu,
                ctx.target.vertices,
                bytemuck::cast_slice(&vertices),
            )?;
            if !indices.is_empty() {
                let target_indices = ctx
                    .target
                    .indices
                    .ok_or("indexed mesh missing target index buffer")?;
                render_interface::upload_buffer(
                    &mut ctx.gpu,
                    target_indices,
                    bytemuck::cast_slice(&indices),
                )?;
            }
            Ok(())
        })
        .with_output_layout(PrepareOutputLayout::AnyRegion),
    )
}

/// Allocates a monotonically increasing process-unique identifier for visual handles
/// (such as `CanvasVisual` and `ImageData`).
#[inline]
#[must_use]
pub(crate) fn next_visual_id() -> u64 {
    NEXT_VISUAL_ID.fetch_add(1, Ordering::Relaxed)
}

#[inline]
#[must_use]
fn f16_bits_to_le_bytes([r, g, b, a]: [u16; 4]) -> [u8; 8] {
    let r = r.to_le_bytes();
    let g = g.to_le_bytes();
    let b = b.to_le_bytes();
    let a = a.to_le_bytes();
    [r[0], r[1], g[0], g[1], b[0], b[1], a[0], a[1]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use matcha_better_tree::context::BuildContext;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::metrics::{Constraints, Measured};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::widget::{Children, Dirty, Draw, LayoutEffect, MeasureChildren, View, Widget};
    use render_interface::TextureExtent;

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

        let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ran_clone = std::sync::Arc::clone(&ran);
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(
            &ProbeView(Mutex::new(Some(move |ctx: &mut Context<'_>| {
                ran_clone.store(true, Ordering::Relaxed);
                f(ctx);
            }))),
            FrameEnv::default(),
            &mut services,
        );
        assert!(ran.load(Ordering::Relaxed), "probe callback must execute");
    }

    #[test]
    fn has_positive_xy_and_rect_mask_validate_bounds() {
        assert!(has_positive_xy(Bounds::xy(10.0, 20.0)));
        assert!(!has_positive_xy(Bounds::xy(0.0, 20.0)));
        assert!(!has_positive_xy(Bounds::xy(10.0, -1.0)));
        assert!(!has_positive_xy(Bounds::xy(f32::NAN, 10.0)));
        assert!(!has_positive_xy(Bounds::xy(f32::INFINITY, 10.0)));

        assert!(rect_mask(Bounds::xy(0.0, 10.0)).is_none());
        let mask = rect_mask(Bounds::xy(30.0, 40.0)).expect("positive bounds produce rect mask");
        assert_eq!(mask.mask.id(), solid_mask_source().id());
        assert_eq!(
            mask.transform,
            Matrix4::new_nonuniform_scaling(&Vector3::new(30.0, 40.0, 1.0))
        );
        assert_eq!(
            solid_mask_source().output_layout(),
            PrepareOutputLayout::AnyRegion
        );
    }

    #[test]
    fn solid_and_gradient_textures_cache_by_content_key() {
        run_with_context(|ctx| {
            let white1 = solid_texture(Color::WHITE, ctx);
            let white2 = solid_texture(Color::rgb(1.0, 1.0, 1.0), ctx);
            let black = solid_texture(Color::BLACK, ctx);
            assert_eq!(white1.id(), white2.id());
            assert_ne!(white1.id(), black.id());
            assert_eq!(white1.output_layout(), PrepareOutputLayout::AnyRegion);
            assert_eq!(white1.descriptor().size, TextureExtent::Fixed([1, 1]));
            assert_eq!(white1.descriptor().format, wgpu::TextureFormat::Rgba16Float);

            let h_grad = LinearGradient::horizontal(Color::BLACK, Color::WHITE);
            let v_grad = LinearGradient::vertical(Color::BLACK, Color::WHITE);
            let other_grad = LinearGradient::horizontal(Color::WHITE, Color::BLACK);

            let lut_h = gradient_lut_texture(&h_grad, ctx);
            let lut_v = gradient_lut_texture(&v_grad, ctx);
            let lut_other = gradient_lut_texture(&other_grad, ctx);

            assert_eq!(lut_h.id(), lut_v.id(), "same stops reuse LUT across directions");
            assert_ne!(lut_h.id(), lut_other.id());
            assert_eq!(lut_h.output_layout(), PrepareOutputLayout::AnyRegion);
            assert_eq!(lut_h.descriptor().size, TextureExtent::Fixed([256, 1]));
            assert_eq!(lut_h.descriptor().format, wgpu::TextureFormat::Rgba16Float);
        });
    }

    #[test]
    fn mesh_from_triangles_validates_counts_and_indices() {
        let v = |x, y| Vertex {
            position: [x, y, 0.0],
            uv: [0.0, 0.0],
        };

        assert!(mesh_from_triangles(Vec::new(), Vec::new(), None, true).is_none());
        assert!(mesh_from_triangles(vec![v(0.0, 0.0), v(1.0, 0.0)], Vec::new(), None, true).is_none());
        assert!(
            mesh_from_triangles(vec![v(0.0, 0.0), v(1.0, 0.0), v(0.0, 1.0)], vec![0, 1], None, true)
                .is_none()
        );
        assert!(
            mesh_from_triangles(
                vec![v(0.0, 0.0), v(1.0, 0.0), v(0.0, 1.0)],
                vec![0, 1, 3],
                None,
                true
            )
            .is_none()
        );

        let non_indexed =
            mesh_from_triangles(vec![v(0.0, 0.0), v(1.0, 0.0), v(0.0, 1.0)], Vec::new(), None, true)
                .expect("valid non-indexed triangle");
        assert_eq!(non_indexed.descriptor().vertex_count, 3);
        assert_eq!(non_indexed.descriptor().index_count, 0);
        assert!(non_indexed.descriptor().non_overlapping);
        assert_eq!(non_indexed.output_layout(), PrepareOutputLayout::AnyRegion);

        let bounds = Some([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]]);
        let indexed = mesh_from_triangles(
            vec![v(0.0, 0.0), v(1.0, 0.0), v(1.0, 1.0)],
            vec![0, 1, 2],
            bounds,
            false,
        )
        .expect("valid indexed triangle");
        assert_eq!(indexed.descriptor().vertex_count, 3);
        assert_eq!(indexed.descriptor().index_count, 3);
        assert_eq!(indexed.descriptor().bounds, bounds);
        assert!(!indexed.descriptor().non_overlapping);
    }

    #[test]
    fn next_visual_id_is_monotonic() {
        let a = next_visual_id();
        let b = next_visual_id();
        let c = next_visual_id();
        assert!(a < b && b < c);
    }
}
