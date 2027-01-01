//! Synchronous presentation of a rendered Scene onto an OS window's GPU surface.

use gpu_utils::gpu::Gpu;
use matcha_window::window::{Window, WindowConfig};
use plain_renderer::{PlainRenderer, PlainRendererConfig, PlainTarget, UnsupportedSampleCount};
use render_interface::{Scene, TextureRegion};

pub(super) struct Presentation {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    renderer: PlainRenderer,
    surface_config: wgpu::SurfaceConfiguration,
    #[cfg(test)]
    pub(super) fail_next_attach: bool,
}

impl Presentation {
    pub fn new(gpu: Gpu, config: PlainRendererConfig) -> Result<Self, UnsupportedSampleCount> {
        let (device, queue) = gpu.context().expect("new GPU has a device and queue");
        let renderer = config
            .bind(gpu.adapter(), &device, &queue)?
            .create_renderer();
        let surface_config = WindowConfig::default().surface_config;
        // Web uses matcha-window's canvas format and its corresponding sRGB render view.
        #[cfg(not(web))]
        let surface_config = wgpu::SurfaceConfiguration {
            format: gpu.preferred_surface_format(),
            ..surface_config
        };
        Ok(Self {
            instance: gpu.instance().clone(),
            adapter: gpu.adapter().clone(),
            device,
            renderer,
            surface_config,
            #[cfg(test)]
            fail_next_attach: false,
        })
    }

    /// Resolve new window requests once. Keep the requested depth mode even
    /// if this adapter cannot multisample the required attachments.
    pub fn resolve_renderer(&self, mut config: PlainRendererConfig) -> PlainRendererConfig {
        if let Err(error) = config.validate(&self.adapter, &self.device) {
            log::warn!("{error}. Using single-sample rendering for this window.");
            config.sample_count = 1;
        }
        config
    }

    pub fn surface_config(&self) -> &wgpu::SurfaceConfiguration {
        &self.surface_config
    }

    pub fn reconfigure_surface(&self, window: &Window) {
        window.surface().reconfigure(&self.device);
    }

    /// Attach on the first drawable frame. Only a successful attachment that
    /// leaves the window surfaceless denotes a headless backend.
    pub fn acquire(
        &mut self,
        window: &mut Window,
    ) -> Result<Option<Frame>, Box<dyn std::error::Error>> {
        if !window.has_surface() {
            #[cfg(test)]
            if std::mem::take(&mut self.fail_next_attach) {
                return Err("simulated surface creation failure".into());
            }
            window.create_surface(&self.instance, &self.device)?;
            if !window.has_surface() {
                return Ok(Some(Frame::Headless));
            }
        }
        Ok(window
            .surface()
            .get_surface_texture(&self.device)?
            .map(Frame::Surface))
    }

    pub fn present(
        &mut self,
        window: &Window,
        history: &mut plain_renderer::RenderHistory,
        frame: Frame,
        scene: &Scene,
        env: &crate::pass::WindowEnv,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let config = PlainRendererConfig {
            sample_count: env.sample_count,
            depth_test: env.depth.test,
        };
        self.renderer.set_config(&self.adapter, config)?;
        let Frame::Surface(frame) = frame else {
            return Ok(());
        };
        let view = window.surface().create_render_view(&frame.texture);
        let region = TextureRegion::whole(&view, window.render_format())?;
        self.renderer.render_incremental(
            scene,
            PlainTarget {
                region,
                logical_size: env.frame.viewport_size,
                clear: wgpu::Color::TRANSPARENT,
                initial: None,
            },
            history,
        )?;
        frame.present();
        Ok(())
    }
}

pub(super) enum Frame {
    Headless,
    Surface(wgpu::SurfaceTexture),
}
