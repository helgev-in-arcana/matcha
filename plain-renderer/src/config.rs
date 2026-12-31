use crate::{PlainRenderer, compositor};
use wgpu::{Adapter, Device, DownlevelFlags, Features, Queue, TextureFormatFeatureFlags};

/// Settings for the plain renderer, independent of a GPU or output window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlainRendererConfig {
    /// Samples per pixel for mesh and clip edges. WebGPU supports 1 and 4.
    /// Native counts of 2, 8 or 16 also require the device feature
    /// `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` and support in all working formats.
    /// Phase snapshots expose the original color and optional depth samples.
    /// Output targets and generated source textures stay single-sampled.
    pub sample_count: u32,
    /// Test and write object depth across all phases of one render. Off by default.
    ///
    /// An explicit Scene depth range clips objects even without a depth test.
    /// Otherwise only depth-tested objects are clipped to `0 <= z <= w`.
    /// Smaller projected `z / w` is closer. Equal depths follow draw order
    /// after any RenderMode sorting. The depth buffer starts at 1.
    /// Masks use clip Z = 0 and skip depth testing.
    /// The initial image blends over the clear color at depth 1.
    /// Zero-alpha fragments are discarded. Ordered and Opaque write depth.
    /// Transparent tests without writes and sorts back to front within a run.
    pub depth_test: bool,
}

impl Default for PlainRendererConfig {
    fn default() -> Self {
        Self {
            sample_count: 1,
            depth_test: false,
        }
    }
}

/// The selected device cannot use the requested MSAA sample count.
#[derive(Debug, thiserror::Error)]
#[error("unsupported MSAA sample count {count}: {reason}")]
pub struct UnsupportedSampleCount {
    count: u32,
    reason: &'static str,
}

impl PlainRendererConfig {
    /// Validates these settings for the device. Supply its adapter and queue.
    pub fn bind(
        self,
        adapter: &Adapter,
        device: &Device,
        queue: &Queue,
    ) -> Result<PlainRendererFactory, UnsupportedSampleCount> {
        self.validate(adapter, device)?;
        Ok(PlainRendererFactory::with_config(device, queue, self))
    }

    /// Check support on this adapter and device without creating pipelines.
    pub fn validate(
        self,
        adapter: &Adapter,
        device: &Device,
    ) -> Result<(), UnsupportedSampleCount> {
        let count = self.sample_count;
        let error = |reason| UnsupportedSampleCount { count, reason };
        match count {
            1 => {}
            2 | 4 | 8 | 16 => {
                if count != 4
                    && !device
                        .features()
                        .contains(Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
                {
                    return Err(error(
                        "enable TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES when requesting the native device",
                    ));
                }
                if !adapter
                    .get_downlevel_capabilities()
                    .flags
                    .contains(DownlevelFlags::MULTISAMPLED_SHADING)
                {
                    return Err(error(
                        "the adapter lacks sample-rate shading for clip masks",
                    ));
                }
                let color = adapter.get_texture_format_features(compositor::COLOR);
                let coverage = adapter.get_texture_format_features(compositor::COVERAGE);
                if !color.flags.sample_count_supported(count)
                    || !coverage.flags.sample_count_supported(count)
                {
                    return Err(error(
                        "both Rgba16Float and R8Unorm must support the requested count",
                    ));
                }
                if !color
                    .flags
                    .contains(TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE)
                {
                    return Err(error("Rgba16Float does not support multisample resolve"));
                }
                if self.depth_test
                    && !adapter
                        .get_texture_format_features(compositor::DEPTH)
                        .flags
                        .sample_count_supported(count)
                {
                    return Err(error("Depth32Float does not support the requested count"));
                }
            }
            _ => return Err(error("expected 1, 2, 4, 8 or 16")),
        }
        Ok(())
    }
}

/// Creates independent renderers using settings validated for one device and queue.
/// Each renderer owns its own working surfaces and resident content.
#[derive(Clone)]
pub struct PlainRendererFactory {
    device: Device,
    queue: Queue,
    config: PlainRendererConfig,
}

impl PlainRendererFactory {
    /// Uses the default renderer settings. Supply the queue belonging to the device.
    pub fn new(device: &Device, queue: &Queue) -> Self {
        Self::with_config(device, queue, PlainRendererConfig::default())
    }

    fn with_config(device: &Device, queue: &Queue, config: PlainRendererConfig) -> Self {
        Self {
            device: device.clone(),
            queue: queue.clone(),
            config,
        }
    }

    /// Creates a renderer with the validated initial settings.
    pub fn create_renderer(&self) -> PlainRenderer {
        PlainRenderer::from_device(&self.device, &self.queue, self.config)
    }
}
