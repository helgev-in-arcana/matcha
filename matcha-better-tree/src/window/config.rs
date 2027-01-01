use std::sync::Arc;

use matcha_window::window::Window as OsWindow;
pub use matcha_window::window::{Fullscreen, Position, Size, Theme, WindowButtons};

#[cfg(not(web))]
pub(crate) type CloseHandler = dyn Fn() + Send + Sync;
#[cfg(web)]
pub(crate) type CloseHandler = dyn Fn();

#[derive(Clone, Default)]
pub(crate) struct WindowSpec {
    pub config: WindowConfig,
    pub renderer: Option<plain_renderer::PlainRendererConfig>,
    pub layout_depth: f32,
    pub cameras: Option<Box<crate::layer::CameraSettings>>,
    pub depth: crate::layer::DepthSettings,
    pub on_close_requested: Option<Arc<CloseHandler>>,
}

/// Declarative window settings. [`Apply::Unspecified`] uses the native default
/// at creation and leaves the current setting alone on updates. For resettable
/// settings, use `Apply::OnChange(None)` to explicitly remove the OS setting.
#[derive(Debug, Clone)]
pub struct WindowConfig {
    pub title: String,
    /// ID of an existing HTML canvas to use when this window is created.
    /// With no ID, winit creates a canvas and appends it to the document.
    #[cfg(web)]
    pub canvas_id: Option<String>,
    pub inner_size: Apply<Size>,
    pub min_inner_size: Apply<Option<Size>>,
    pub max_inner_size: Apply<Option<Size>>,
    pub resizable: Apply<bool>,
    pub resize_increments: Apply<Option<Size>>,
    pub position: Apply<Position>,

    pub maximized: Apply<bool>,
    pub fullscreen: Apply<Option<Fullscreen>>,

    pub visible: Apply<bool>,
    pub transparent: bool,
    pub decorations: Apply<bool>,
    pub preferred_theme: Apply<Option<Theme>>,

    pub enabled_buttons: Apply<WindowButtons>,
    pub active: bool,
}

/// Controls when a window setting is sent to the OS.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Apply<T> {
    /// Use the native default at creation and skip subsequent updates.
    #[default]
    Unspecified,
    /// Apply on creation and on every widget update, even if the value is unchanged.
    Always(T),
    /// Use only when the native window is first created.
    Init(T),
    /// Apply at creation and when the declaration changes. An unchanged
    /// declaration preserves changes made by the user or window manager.
    /// The OS may clamp or defer the request. It is not retried every frame.
    OnChange(T),
}

impl<T> Apply<T> {
    /// Returns the declared value for creation, or `None` when unspecified.
    pub fn into_value(self) -> Option<T> {
        match self {
            Self::Unspecified => None,
            Self::Always(value) | Self::Init(value) | Self::OnChange(value) => Some(value),
        }
    }
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            title: "Matcha Window".into(),
            #[cfg(web)]
            canvas_id: None,
            inner_size: Apply::Unspecified,
            min_inner_size: Apply::Unspecified,
            max_inner_size: Apply::Unspecified,
            resizable: Apply::Always(true),
            resize_increments: Apply::Unspecified,
            position: Apply::Unspecified,
            maximized: Apply::Init(false),
            fullscreen: Apply::Unspecified,
            visible: Apply::Always(true),
            transparent: false,
            decorations: Apply::Always(true),
            preferred_theme: Apply::Unspecified,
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
            inner_size: self.inner_size.into_value(),
            surface_config,
            canvas_id: self.canvas_id.clone(),
        };

        #[cfg(not(web))]
        let defaults = matcha_window::window::WindowConfig::default();
        #[cfg(not(web))]
        matcha_window::window::WindowConfig {
            title: self.title.clone(),
            inner_size: self.inner_size.into_value(),
            surface_config,
            min_inner_size: self.min_inner_size.into_value().flatten(),
            max_inner_size: self.max_inner_size.into_value().flatten(),
            position: self.position.into_value(),
            resizable: self.resizable.into_value().unwrap_or(defaults.resizable),
            enabled_buttons: self
                .enabled_buttons
                .into_value()
                .unwrap_or(defaults.enabled_buttons),
            maximized: self.maximized.into_value().unwrap_or(defaults.maximized),
            fullscreen: self.fullscreen.into_value().flatten(),
            visible: self.visible.into_value().unwrap_or(defaults.visible),
            transparent: self.transparent,
            decorations: self
                .decorations
                .into_value()
                .unwrap_or(defaults.decorations),
            preferred_theme: self.preferred_theme.into_value().flatten(),
            resize_increments: self.resize_increments.into_value().flatten(),
            active: self.active,
        }
    }

    pub(crate) fn apply_updates(&self, previous: &Self, window: &OsWindow) {
        window.set_title(&self.title);
        // Leaving fullscreen can restore the old window placement. Restore
        // first so it cannot overwrite a one-shot position or size request.
        let fullscreen = update(self.fullscreen, previous.fullscreen);
        let maximized = update(self.maximized, previous.maximized);
        if fullscreen == Some(None) {
            window.set_fullscreen(None);
        }
        if maximized == Some(false) {
            window.set_maximized(false);
        }
        if let Some(value) = update(self.decorations, previous.decorations) {
            window.set_decorations(value);
        }
        if let Some(value) = update(self.resizable, previous.resizable) {
            window.set_resizable(value);
        }
        if let Some(value) = update(self.min_inner_size, previous.min_inner_size) {
            window.set_min_inner_size(value);
        }
        if let Some(value) = update(self.max_inner_size, previous.max_inner_size) {
            window.set_max_inner_size(value);
        }
        if let Some(value) = update(self.resize_increments, previous.resize_increments) {
            window.set_resize_increments(value);
        }
        if let Some(size) = update(self.inner_size, previous.inner_size) {
            let [width, height] = physical_size(size, window.dpi());
            window.request_inner_size(width, height);
        }
        if let Some(position) = update(self.position, previous.position) {
            window.set_outer_position(position);
        }
        if maximized == Some(true) {
            window.set_maximized(true);
        }
        if let Some(Some(mode)) = fullscreen {
            window.set_fullscreen(Some(mode));
        }
        if let Some(value) = update(self.visible, previous.visible) {
            window.set_visible(value);
        }
        if let Some(value) = update(self.preferred_theme, previous.preferred_theme) {
            window.set_theme(value);
        }
        if let Some(value) = update(self.enabled_buttons, previous.enabled_buttons) {
            window.set_enabled_buttons(value);
        }
    }
}

fn update<T: Copy + PartialEq>(setting: Apply<T>, previous: Apply<T>) -> Option<T> {
    match setting {
        Apply::Always(value) => Some(value),
        Apply::OnChange(value) if setting != previous => Some(value),
        _ => None,
    }
}

fn physical_size(size: Size, dpi: f64) -> [u32; 2] {
    match size {
        Size::Physical { width, height } => [width, height],
        Size::Logical { width, height } => {
            let scale = crate::dpi::normalize_scale_factor(dpi);
            [
                (width * scale).round() as u32,
                (height * scale).round() as u32,
            ]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_updates_distinguish_clear_from_omission() {
        let initial = Apply::OnChange(Some(Fullscreen::Borderless));
        let clear = Apply::OnChange(None);
        assert_eq!(update(Apply::Unspecified, initial), None);
        assert_eq!(update(clear, Apply::Unspecified), Some(None));
        assert_eq!(update(clear, initial), Some(None));
        assert_eq!(update(clear, clear), None);
        assert_eq!(update(initial, clear), Some(Some(Fullscreen::Borderless)));
        assert_eq!(update(Apply::Always(None), clear), Some(None));
    }

    #[cfg(not(web))]
    #[test]
    fn unspecified_uses_native_defaults_only_at_creation() {
        let native = matcha_window::window::WindowConfig::default();
        let config = WindowConfig {
            resizable: Apply::Unspecified,
            maximized: Apply::Unspecified,
            visible: Apply::Unspecified,
            decorations: Apply::Unspecified,
            enabled_buttons: Apply::Unspecified,
            min_inner_size: Apply::OnChange(Some([320, 240].into())),
            ..Default::default()
        }
        .to_inner_config(native.surface_config);
        assert_eq!(config.resizable, native.resizable);
        assert_eq!(config.maximized, native.maximized);
        assert_eq!(config.visible, native.visible);
        assert_eq!(config.decorations, native.decorations);
        assert_eq!(config.enabled_buttons, native.enabled_buttons);
        assert_eq!(config.min_inner_size, Some([320, 240].into()));
        assert_eq!(update(Apply::Unspecified, Apply::Always(false)), None);
    }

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
    fn creation_applies_declared_values_and_preserves_application_surface_settings() {
        let mut surface = matcha_window::window::WindowConfig::default().surface_config;
        surface.width = 913;
        surface.height = 717;
        surface.desired_maximum_frame_latency = 2;
        let config = WindowConfig {
            title: "test".into(),
            #[cfg(web)]
            canvas_id: Some("preview".into()),
            inner_size: Apply::Init([500, 400].into()),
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
