//! Synchronous presentation of a rendered Scene onto an OS window's GPU surface.

use gpu_utils::gpu::Gpu;
use matcha_window::window::{Window, WindowConfig, WindowError};
use plain_renderer::{PlainRenderer, PlainRendererConfig, PlainTarget, UnsupportedSampleCount};
use render_interface::{Scene, TextureRegion};

pub(super) struct Presentation {
    instance: wgpu::Instance,
    device: wgpu::Device,
    renderer: PlainRenderer,
    surface_config: wgpu::SurfaceConfiguration,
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
            device,
            renderer,
            surface_config,
        })
    }

    pub fn surface_config(&self) -> &wgpu::SurfaceConfiguration {
        &self.surface_config
    }

    /// Return whether the window needs an initial frame, including on headless backends.
    pub fn attach(&self, window: &mut Window) -> Result<bool, WindowError> {
        if window.has_surface() {
            return Ok(false);
        }
        window.create_surface(&self.instance, &self.device)?;
        Ok(true)
    }

    pub fn reconfigure_surface(&self, window: &Window) {
        window.surface().reconfigure(&self.device);
    }

    /// Acquire before changing the tree. Headless backends intentionally have no surface.
    pub fn acquire(&self, window: &Window) -> Result<Option<Frame>, Box<dyn std::error::Error>> {
        if !window.has_surface() {
            return Ok(Some(Frame::Headless));
        }
        Ok(window
            .surface()
            .get_surface_texture(&self.device)?
            .map(Frame::Surface))
    }

    pub fn present(
        &mut self,
        window: &Window,
        frame: Frame,
        scene: &Scene,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let Frame::Surface(frame) = frame else {
            return Ok(());
        };
        let view = window.surface().create_render_view(&frame.texture);
        let region = TextureRegion::whole(&view, window.render_format())?;
        let logical_size = crate::dpi::logical_size_from_physical(
            region.size(),
            crate::dpi::window_scale_factor(window),
        );
        self.renderer.render(
            scene,
            PlainTarget {
                region,
                logical_size,
                clear: wgpu::Color::TRANSPARENT,
                initial: None,
            },
        )?;
        frame.present();
        Ok(())
    }
}

pub(super) enum Frame {
    Headless,
    Surface(wgpu::SurfaceTexture),
}
