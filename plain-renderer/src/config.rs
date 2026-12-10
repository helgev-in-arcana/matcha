use crate::{PlainRenderer, compositor};
use wgpu::{Adapter, Device, DownlevelFlags, Features, Queue, TextureFormatFeatureFlags};

/// Settings for the plain renderer, independent of a GPU or output window.
#[derive(Debug, Clone, Copy)]
pub struct PlainRendererConfig {
    /// Samples per pixel for mesh and clip edges. WebGPU supports 1 and 4.
    /// Native counts of 2, 8 or 16 also require the device feature
    /// `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` and support in both working formats.
    /// Output targets, source textures and phase snapshots stay single-sampled.
    pub sample_count: u32,
}

impl Default for PlainRendererConfig {
    fn default() -> Self {
        Self { sample_count: 1 }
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
            }
            _ => return Err(error("expected 1, 2, 4, 8 or 16")),
        }
        Ok(PlainRendererFactory::with_config(device, queue, self))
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

    /// Creates a renderer whose sample count stays fixed throughout its lifetime.
    pub fn create_renderer(&self) -> PlainRenderer {
        PlainRenderer::from_device(&self.device, &self.queue, self.config)
    }
}
