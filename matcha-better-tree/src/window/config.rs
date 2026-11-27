use std::sync::Arc;

use matcha_window::window::{Fullscreen, Position, Size, Theme, Window as OsWindow, WindowButtons};

#[cfg(not(web))]
pub(crate) type CloseHandler = dyn Fn() + Send + Sync;
#[cfg(web)]
pub(crate) type CloseHandler = dyn Fn();

#[derive(Clone, Copy)]
pub(crate) struct WindowSpec<'a> {
    pub config: &'a WindowConfig,
    pub on_close_requested: Option<&'a Arc<CloseHandler>>,
}

/// Declarative window settings. Optional fields use None for "leave unspecified"
/// at creation and "do not update" afterwards; None does not clear an OS setting.
#[derive(Debug, Clone)]
pub struct WindowConfig {
    pub title: String,
    /// ID of an existing HTML canvas to use when this window is created.
    /// With no ID, winit creates a canvas and appends it to the document.
    #[cfg(web)]
    pub canvas_id: Option<String>,
    pub inner_size: Option<Apply<Size>>,
    pub min_inner_size: Option<Apply<Size>>,
    pub max_inner_size: Option<Apply<Size>>,
    pub resizable: Apply<bool>,
    pub resize_increments: Option<Apply<Size>>,
    pub position: Option<Apply<Position>>,

    pub maximized: Apply<bool>,
    pub fullscreen: Option<Apply<Fullscreen>>,

    pub visible: Apply<bool>,
    pub transparent: bool,
    pub decorations: Apply<bool>,
    pub preferred_theme: Option<Apply<Theme>>,

    pub enabled_buttons: Apply<WindowButtons>,
    pub active: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Apply<T> {
    /// Apply on creation and on every widget update, even if the value is unchanged.
    Always(T),
    /// Use only when the native window is first created.
    Init(T),
}

impl<T> Apply<T> {
    pub fn into_value(self) -> T {
        match self {
            Self::Always(value) | Self::Init(value) => value,
        }
    }
}

impl<T: Copy> Apply<T> {
    fn update_value(self) -> Option<T> {
        match self {
            Self::Always(value) => Some(value),
            Self::Init(_) => None,
        }
    }
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            title: "Matcha Window".into(),
            #[cfg(web)]
            canvas_id: None,
            inner_size: None,
            min_inner_size: None,
            max_inner_size: None,
            resizable: Apply::Always(true),
            resize_increments: None,
            position: None,
            maximized: Apply::Init(false),
            fullscreen: None,
            visible: Apply::Always(true),
            transparent: false,
            decorations: Apply::Always(true),
            preferred_theme: None,
            enabled_buttons: Apply::Always(WindowButtons::default()),
            active: true,
        }
    }
}

impl WindowConfig {
    pub(crate) fn to_inner_config(
        &self,
        surface_config: wgpu::SurfaceConfiguration,
    ) -> matcha_window::window::WindowConfig {
        #[cfg(web)]
        return matcha_window::window::WindowConfig {
            title: self.title.clone(),
            inner_size: self.inner_size.map(Apply::into_value),
            surface_config,
            canvas_id: self.canvas_id.clone(),
        };

        #[cfg(not(web))]
        matcha_window::window::WindowConfig {
            title: self.title.clone(),
            inner_size: self.inner_size.map(Apply::into_value),
            surface_config,
            min_inner_size: self.min_inner_size.map(Apply::into_value),
            max_inner_size: self.max_inner_size.map(Apply::into_value),
            position: self.position.map(Apply::into_value),
            resizable: self.resizable.into_value(),
            enabled_buttons: self.enabled_buttons.into_value(),
            maximized: self.maximized.into_value(),
            fullscreen: self.fullscreen.map(Apply::into_value),
            visible: self.visible.into_value(),
            transparent: self.transparent,
            decorations: self.decorations.into_value(),
            preferred_theme: self.preferred_theme.map(Apply::into_value),
            resize_increments: self.resize_increments.map(Apply::into_value),
            active: self.active,
        }
    }

    pub(crate) fn apply_updates(&self, window: &OsWindow) {
        window.set_title(&self.title);
        if let Some(size) = self.inner_size.and_then(Apply::update_value) {
            let [width, height] = physical_size(size, window.dpi());
            window.request_inner_size(width, height);
        }
        if let Some(value) = self.min_inner_size.and_then(Apply::update_value) {
            window.set_min_inner_size(Some(value));
        }
        if let Some(value) = self.max_inner_size.and_then(Apply::update_value) {
            window.set_max_inner_size(Some(value));
        }
        if let Some(value) = self.resize_increments.and_then(Apply::update_value) {
            window.set_resize_increments(Some(value));
        }
        if let Some(value) = self.position.and_then(Apply::update_value) {
            window.set_outer_position(value);
        }
        if let Some(value) = self.resizable.update_value() {
            window.set_resizable(value);
        }
        if let Some(value) = self.maximized.update_value() {
            window.set_maximized(value);
        }
        if let Some(value) = self.fullscreen.and_then(Apply::update_value) {
            window.set_fullscreen(Some(value));
        }
        if let Some(value) = self.visible.update_value() {
            window.set_visible(value);
        }
        if let Some(value) = self.decorations.update_value() {
            window.set_decorations(value);
        }
        if let Some(value) = self.preferred_theme.and_then(Apply::update_value) {
            window.set_theme(Some(value));
        }
        if let Some(value) = self.enabled_buttons.update_value() {
            window.set_enabled_buttons(value);
        }
    }
}

fn physical_size(size: Size, dpi: f64) -> [u32; 2] {
    match size {
        Size::Physical { width, height } => [width, height],
        Size::Logical { width, height } => {
            let scale = crate::dpi::normalize_scale_factor(dpi);
            [(width * scale).round() as u32, (height * scale).round() as u32]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logical_size_uses_live_dpi_while_physical_size_is_unchanged() {
        assert_eq!(
            physical_size(
                Size::Logical {
                    width: 101.0,
                    height: 50.0
                },
                1.5
            ),
            [152, 75]
        );
        assert_eq!(physical_size([101, 50].into(), 1.5), [101, 50]);
    }

    #[test]
    fn creation_unwraps_both_policies_and_preserves_application_surface_settings() {
        let mut surface = matcha_window::window::WindowConfig::default().surface_config;
        surface.width = 913;
        surface.height = 717;
        surface.desired_maximum_frame_latency = 2;
        let config = WindowConfig {
            title: "test".into(),
            #[cfg(web)]
            canvas_id: Some("preview".into()),
            inner_size: Some(Apply::Init([500, 400].into())),
            resizable: Apply::Always(false),
            maximized: Apply::Init(true),
            ..WindowConfig::default()
        }
        .to_inner_config(surface.clone());
        assert_eq!(config.title, "test");
        assert_eq!(config.inner_size, Some([500, 400].into()));
        assert_eq!(config.surface_config, surface);
        #[cfg(web)]
        assert_eq!(config.canvas_id.as_deref(), Some("preview"));
        #[cfg(not(web))]
        {
            assert!(!config.resizable);
            assert!(config.maximized);
        }
    }
}
