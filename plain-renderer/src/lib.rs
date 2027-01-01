//! GUI scene composition and renderer-owned GPU residency.
//!
//! Scene input and source preparation use the render-interface contract. The
//! renderer does not depend on a UI framework or widget implementation.
//! Scene definitions are borrowed only during render. Internal planning, residency,
//! placement and composition types are deliberately not part of the public API.
//! CPU errors discard an unsubmitted recording. GPU errors remain on wgpu's error
//! channel; successful submission is not a GPU validation or completion receipt.
//!
//! [PlainRenderer::render_incremental] keeps one resolved linear image per
//! [RenderHistory]. It compares sorted, clipped objects and replays all objects
//! intersecting changed regions. The final output still covers the whole target
//! region. Histories are caller-owned and separate from renderer cache budgets.
//!
//! Source images support R8Unorm, Rgba8Unorm, Rgba8UnormSrgb and Rgba16Float.
//! Destinations additionally support Bgra8Unorm/Bgra8UnormSrgb, but not R8Unorm.
//! The working colour image uses Rgba16Float; coverage uses R8Unorm.
//! [`PlainRendererConfig`] optionally enables MSAA and a Depth32Float object
//! depth buffer with the same sample count as the working colour. The default
//! single-sample mode and WebGPU's 4× mode need no optional device features.
//! A phase's sources read the original work color and optional depth samples
//! before any draws or depth clears in that phase. Only final output needs a resolve.
//! Final destinations are rectangular regions of
//! single-layer/mip/sample 2D views. Composition and snapshots use region-local
//! coordinates; only the final output is offset into the destination texture.
//! Unsupported descriptors fail before source callbacks run.
//! AnyRegion providers generate directly into texture rectangles or aligned mesh
//! slices in shared pages. WholeResource providers use complete output resources
//! and, in atlas mode, a subsequent placement copy. Pages are separated by actual
//! usage and mesh binding role so simultaneous writable bindings do not alias.
//!
//! The dedicated-resource path is the correctness reference. Both modes use a
//! soft resident-content budget (default 128 MiB); the current frame stays pinned.
//! Reusable generation outputs have a separate retained budget (default 16 MiB).
//! Attachments, parameters and driver/in-flight storage are not charged to either.
//! A renderer must be recreated when its device is replaced;
//! providers capturing device-specific pipelines must also recreate those captures.
mod compositor;
mod config;
mod damage;
mod frame;
mod history;
mod plan;
mod resources;
mod validation;
use compositor::Compositor;
pub use config::{PlainRendererConfig, PlainRendererFactory, UnsupportedSampleCount};
use frame::Surfaces;
pub use history::RenderHistory;
use render_interface::*;
use resources::ResourceStore;
pub use resources::{
    PlacementMode,
    placement::{AtlasConfig, PlacementStats},
    relocation::RelocationStats,
};
/// Destination for the contract's premultiplied linear-light composition.
///
/// Source sampling and the working image supply premultiplied linear RGB. Final
/// output to non-sRGB Unorm or Float views keeps those linear values (subject to
/// the format's precision/range). An sRGB view hardware-encodes RGB on write;
/// alpha stays linear. This applies equally to an explicitly enabled sRGB view
/// of an Unorm texture. No transfer function is inferred from the destination's
/// role as an offscreen image or a displayed surface.
///
/// Presentation belongs to the caller. A WebGPU canvas's preferred texture
/// format is Unorm, while its `colorSpace`/`alphaMode` define how stored values
/// are displayed. Select the view and any final presentation conversion for that
/// encoding; see [WebGPU colour encoding](https://gpuweb.github.io/gpuweb/#color-spaces).
/// In particular, encoding premultiplied linear RGB does not generally produce
/// RGB premultiplied in the encoded space. An sRGB view alone therefore does not
/// adapt translucent output for a canvas expecting encoded premultiplied RGB.
/// An opaque result can use the sRGB view directly for sRGB-encoded presentation;
/// transparent presentation may need unpremultiply, encode, and re-premultiply.
/// This renderer performs no gamut, tone-mapping, or presentation-alpha conversion.
pub struct PlainTarget<'a> {
    /// Destination rectangle and declared attachment view format. Rendering
    /// replaces only this region, preserving pixels elsewhere in the texture.
    pub region: TextureRegion<'a>,
    /// Scene coordinate extent from `(0, 0)` to `logical_size`, mapped onto the
    /// destination region's pixel size. Both dimensions must be finite and
    /// positive. The physical viewport is determined by `region.origin()` and
    /// `region.size()` independently of this logical extent.
    pub logical_size: [f32; 2],
    /// Initial premultiplied linear-light RGBA, independent of output view format.
    pub clear: wgpu::Color,
    /// Optional sampled initial region, composited over clear before phase zero.
    /// Its pixel extent must equal `region.size()`; origins and underlying texture
    /// sizes may differ. Sampling clamps to this region's texel centers. Its
    /// texture must differ from the destination and any source output texture.
    pub initial: Option<TextureRegion<'a>>,
}

#[derive(Debug, thiserror::Error)]
pub enum PlainError {
    #[error("invalid scene: {0}")]
    Invalid(String),
    #[error("resource {id} preparation failed: {source}")]
    Prepare { id: u64, source: PrepareError },
}
#[derive(Debug, Default, Clone, Copy)]
/// Recording counters and managed-capacity estimates. Counters may include work
/// discarded after a CPU error; they never certify GPU completion. Capacity
/// excludes driver overhead and resources retained only by in-flight submissions.
pub struct RenderStats {
    /// Successfully recorded source callbacks, including later-aborted recordings.
    pub prepared: usize,
    pub cache_hits: usize,
    pub draw_calls: usize,
    /// Render passes containing compositor draws; attachment-only clears are excluded.
    pub draw_batches: usize,
    pub mask_passes: usize,
    /// Extra image copies for phase snapshots. Resolving an MSAA attachment
    /// in its render pass does not require a copy.
    pub snapshot_copies: usize,
    /// Logical resident content, excluding page slack and temporary outputs.
    pub cache_bytes: u64,
    pub placement: PlacementStats,
    pub evicted: usize,
    /// Newly created bind groups during recording; a stable warm frame reuses them.
    pub bind_groups: usize,
    pub output_texture_allocations: usize,
    pub output_buffer_allocations: usize,
    /// Backend placement copies after logical image generation (not provider
    /// commands or explicit compaction). Direct AnyRegion preparation is zero.
    pub preparation_texture_copies: usize,
    /// Backend placement copies for vertex/index outputs, counted separately.
    pub preparation_buffer_copies: usize,
    /// Retained generation outputs, excluding the current resident content.
    pub scratch_bytes: u64,
    pub scratch_peak_bytes: u64,
    pub scratch_reuses: usize,
    /// A frame's required resident working set may exceed the soft budget.
    pub over_budget_bytes: u64,
    /// Total colour, mask and depth attachment capacity, including the spare set.
    pub working_bytes: u64,
    /// Total retained uniform arena capacity across all configuration variants.
    pub parameter_bytes: u64,
}

/// Owns the renderer's device-local resources and submission order.
pub struct PlainRenderer {
    // The allocation also identifies this renderer across moves. Native device
    // IDs can repeat in different wgpu instances.
    device: std::sync::Arc<wgpu::Device>,
    queue: wgpu::Queue,
    compositor: Compositor,
    // At most ten supported sample-count/depth combinations. No alternate
    // pipelines or attachments are allocated until a setting actually changes.
    inactive: Vec<Compositor>,
    spare: Option<(PlainRendererConfig, Surfaces)>,
    resources: ResourceStore,
    preparation: plan::FramePlan,
    surfaces: Option<Surfaces>,
    stats: RenderStats,
}
impl PlainRenderer {
    /// Creates a single-sample renderer without depth testing. Use [`PlainRendererConfig`]
    /// to enable MSAA or depth testing.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self::from_device(device, queue, PlainRendererConfig::default())
    }

    fn from_device(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: PlainRendererConfig,
    ) -> Self {
        Self {
            device: std::sync::Arc::new(device.clone()),
            queue: queue.clone(),
            compositor: Compositor::new(device, queue, config),
            inactive: Vec::new(),
            spare: None,
            resources: ResourceStore::new(device),
            preparation: plan::FramePlan::default(),
            surfaces: None,
            stats: RenderStats::default(),
        }
    }
    /// Select settings for subsequent frames on this device. Supply the device's
    /// adapter. Invalid settings leave the active configuration untouched.
    /// Variants share content caches and the preparation plan. Retain one
    /// additional set of attachments for alternating window configurations.
    pub fn set_config(
        &mut self,
        adapter: &wgpu::Adapter,
        config: PlainRendererConfig,
    ) -> Result<(), UnsupportedSampleCount> {
        let old = self.compositor.config;
        if old == config {
            return Ok(());
        }
        let next = if let Some(i) = self.inactive.iter().position(|c| c.config == config) {
            self.inactive.swap_remove(i)
        } else {
            config.validate(adapter, &self.device)?;
            Compositor::new(&self.device, &self.queue, config)
        };
        // Release bindings to old resource pages before parking the pipelines.
        self.compositor.clear_bind_groups();
        self.inactive
            .push(std::mem::replace(&mut self.compositor, next));
        let previous = self.surfaces.take();
        if self.spare.as_ref().is_some_and(|(key, _)| *key == config) {
            self.surfaces = self.spare.take().map(|(_, surfaces)| surfaces);
        }
        if let Some(surfaces) = previous {
            self.spare = Some((old, surfaces));
        }
        self.refresh_resource_stats();
        Ok(())
    }

    pub fn stats(&self) -> RenderStats {
        self.stats
    }
    /// Drops resident content. Providers must resupply definitions on subsequent calls.
    pub fn clear_cache(&mut self) {
        self.resources.clear();
        self.compositor.clear_bind_groups();
        self.refresh_resource_stats();
    }
    /// Changes physical placement and clears resident content, leaving Scene IDs intact.
    pub fn set_placement_mode(&mut self, mode: PlacementMode) {
        self.resources.set_mode(mode);
        self.compositor.clear_bind_groups();
        self.refresh_resource_stats();
    }
    pub fn set_atlas_config(&mut self, config: AtlasConfig) -> Result<(), PlainError> {
        self.resources.set_config(config)?;
        self.compositor.clear_bind_groups();
        self.refresh_resource_stats();
        Ok(())
    }
    /// Soft logical-content budget. Eviction occurs after successful submission;
    /// all resources used by that frame remain pinned even when over budget.
    pub fn set_cache_budget(&mut self, bytes: u64) {
        self.resources.set_budget(bytes);
        self.refresh_resource_stats();
    }
    /// Repack resident content using GPU copies, without source callbacks or
    /// readback. Source and replacement capacity coexist while copies are in flight.
    /// This heuristic need not reduce capacity for every distribution of sizes.
    /// Dedicated storage has no shared-page fragmentation and is left unchanged.
    pub fn compact_resources(&mut self) -> Result<RelocationStats, PlainError> {
        self.compact_resources_with_budget(u64::MAX)
    }
    /// Declines the complete relocation before allocation/recording if its
    /// logical copy volume exceeds the limit. Resident placement remains usable.
    pub fn compact_resources_with_budget(
        &mut self,
        max_copy_bytes: u64,
    ) -> Result<RelocationStats, PlainError> {
        if self.resources.placement_mode() == PlacementMode::Dedicated {
            let placement = self.resources.placement_stats();
            return Ok(RelocationStats {
                peak_managed_bytes: placement.reserved_texture_bytes
                    + placement.reserved_mesh_bytes,
                placement,
                ..Default::default()
            });
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("plain renderer transactional relocation"),
            });
        let plan = self
            .resources
            .plan_relocation(&mut encoder, max_copy_bytes)?;
        let stats = plan.stats;
        self.queue.submit([encoder.finish()]);
        self.resources.commit_relocation(plan);
        self.compositor.clear_bind_groups();
        self.refresh_resource_stats();
        Ok(stats)
    }
    /// Limits retained generation outputs; it does not reject large generators.
    pub fn set_scratch_budget(&mut self, bytes: u64) {
        self.resources.set_scratch_budget(bytes);
        self.refresh_resource_stats();
    }
    /// On a provider panic with unwinding enabled, discards unsubmitted work and
    /// residents prepared by that recording, restores reusable workspace, then
    /// resumes the original panic. A caller catching it can render again without
    /// clearing residents from submitted frames. Provider-owned side effects are
    /// not rolled back; panic=abort terminates the process and cannot run this cleanup.
    pub fn render(&mut self, scene: &Scene, target: PlainTarget<'_>) -> Result<(), PlainError> {
        self.render_frame(scene, target, None)
    }

    /// Replace the entire destination region, reusing unchanged pixels from
    /// a previous successful submission. The destination need not be preserved.
    /// Multiple phases, per-object generators and initial images use the full
    /// path. As with [Self::render], shared resource IDs must name immutable content.
    pub fn render_incremental(
        &mut self,
        scene: &Scene,
        target: PlainTarget<'_>,
        history: &mut RenderHistory,
    ) -> Result<(), PlainError> {
        self.render_frame(scene, target, Some(history))
    }

    fn render_frame(
        &mut self,
        scene: &Scene,
        target: PlainTarget<'_>,
        history: Option<&mut RenderHistory>,
    ) -> Result<(), PlainError> {
        self.stats = RenderStats::default();
        self.resources.begin()?;
        if let Err(error) = self.preparation.rebuild(scene).and_then(|()| {
            validation::validate(&self.device, &mut self.resources, scene, &target)?;
            Ok(())
        }) {
            self.refresh_resource_stats();
            return Err(error);
        }
        let size = target.region.size();
        if self.surfaces.as_ref().is_none_or(|s| s.size != size) {
            self.surfaces = Some(Surfaces::new(&self.device, size, self.compositor.config));
        }
        let result = frame::encode(
            &self.device,
            &mut self.compositor,
            &mut self.resources,
            scene,
            &self.preparation,
            target,
            self.surfaces.as_ref().expect("surfaces were initialized"),
            &mut self.stats,
            history.as_deref(),
        );
        match result {
            Ok((frame, staged)) => {
                // Queue writes occur only after every fallible CPU callback. The queue
                // orders this upload before the command buffer's uniform reads.
                self.queue
                    .write_buffer(&frame.uniforms, 0, &frame.storage.bytes);
                self.queue.submit([frame.encoder.finish()]);
                if let Some(history) = history {
                    *history = staged;
                }
                self.compositor.restore_workspace(frame.storage);
                self.resources.finish(scene);
            }
            Err(failure) => {
                self.resources.abort();
                self.refresh_resource_stats();
                return match failure {
                    frame::FrameFailure::Recording(error) => Err(error),
                    frame::FrameFailure::Unwind(payload) => std::panic::resume_unwind(payload),
                };
            }
        }
        self.refresh_resource_stats();
        Ok(())
    }
    fn refresh_resource_stats(&mut self) {
        self.stats.prepared = self.resources.stats.prepared;
        self.stats.cache_hits = self.resources.stats.cache_hits;
        self.stats.output_buffer_allocations = self.resources.stats.output_buffer_allocations;
        self.stats.output_texture_allocations = self.resources.stats.output_texture_allocations;
        self.stats.preparation_texture_copies = self.resources.stats.preparation_texture_copies;
        self.stats.preparation_buffer_copies = self.resources.stats.preparation_buffer_copies;
        let scratch = self.resources.scratch_stats();
        self.stats.output_buffer_allocations += scratch.buffer_allocations;
        self.stats.output_texture_allocations += scratch.image_allocations;
        self.stats.scratch_bytes = scratch.pooled_bytes;
        self.stats.scratch_peak_bytes = scratch.peak_bytes;
        self.stats.scratch_reuses = scratch.image_reuses + scratch.buffer_reuses;
        self.stats.evicted = self.resources.stats.evicted;
        self.stats.over_budget_bytes = self.resources.over_budget_bytes();
        self.stats.cache_bytes = self.resources.cache_bytes();
        self.stats.placement = self.resources.placement_stats();
        self.stats.working_bytes = self.surfaces.as_ref().map_or(0, |s| s.working_bytes)
            + self.spare.as_ref().map_or(0, |(_, s)| s.working_bytes);
        self.stats.parameter_bytes = std::iter::once(&self.compositor)
            .chain(&self.inactive)
            .filter_map(|c| c.parameter_buffer.as_ref())
            .map(wgpu::Buffer::size)
            .sum();
    }
}
impl Renderer for PlainRenderer {
    type Target<'a> = PlainTarget<'a>;
    type Error = PlainError;
    fn render(&mut self, scene: &Scene, target: PlainTarget<'_>) -> Result<(), PlainError> {
        PlainRenderer::render(self, scene, target)
    }
}
