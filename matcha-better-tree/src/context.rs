use std::any::Any;
use std::sync::Arc;

use matcha_window::clipboard::Clipboard;
use matcha_window::window::CursorIcon;
use web_time::Instant;

use crate::env::{EnvMask, FrameEnv, GeometryEnvironment};
use crate::services::{PlatformState, SharedServices};

/// Environment and service context supplied to widget callbacks.
///
/// Environment getters take exclusive access to record the current callback's reads.
///
/// In an [`App`](crate::app::App), cursor and IME settings belong to the enclosing window.
/// Widgets outside all windows read [`CursorIcon::Default`], disabled IME, and no IME cursor
/// area. Writes to these settings have no effect there. Standalone trees keep the settings
/// in the host's [`Services`](crate::services::Services).
pub struct Context<'a> {
    env: FrameEnv,
    overrides: EnvMask,
    env_reads: Option<&'a mut EnvMask>,
    platform: Option<&'a mut PlatformState>,
    services: &'a mut SharedServices,
}

impl<'a> Context<'a> {
    pub(crate) fn new(
        env: FrameEnv,
        platform: Option<&'a mut PlatformState>,
        services: &'a mut SharedServices,
    ) -> Self {
        Self {
            env,
            overrides: EnvMask::empty(),
            env_reads: None,
            platform,
            services,
        }
    }

    /// Reborrow services for one node. Metrics are scoped; resource changes persist, and
    /// cursor/IME changes persist when this context has a window or standalone platform scope.
    /// Environment reads remain attributed to the current callback across reborrows.
    /// The scoped context cannot escape the parent borrow.
    /// ```compile_fail
    /// use matcha_better_tree::context::Context;
    /// fn escape<'a>(parent: &mut Context<'a>) -> Context<'a> {
    ///     parent.reborrow()
    /// }
    /// ```
    pub fn reborrow(&mut self) -> Context<'_> {
        Context {
            env: self.env,
            overrides: self.overrides,
            env_reads: self.env_reads.as_deref_mut(),
            platform: self.platform.as_deref_mut(),
            services: self.services,
        }
    }

    /// Run one callback with a fresh recorder and return its result and direct reads together.
    /// Nested observations are isolated; ordinary reborrows retain the current recorder.
    /// The parent's recorder is never replaced, including when the callback unwinds.
    #[must_use]
    pub(crate) fn observe_env_reads<R>(
        &mut self,
        callback: impl FnOnce(&mut Context<'_>) -> R,
    ) -> (R, EnvMask) {
        let mut reads = EnvMask::empty();
        let result = {
            let mut scoped = self.reborrow();
            scoped.env_reads = Some(&mut reads);
            callback(&mut scoped)
        };
        (result, reads)
    }

    /// Tree bookkeeping and unobserved callbacks must not add reads to their caller's record.
    pub(crate) fn unobserved(&mut self) -> Context<'_> {
        let mut context = self.reborrow();
        context.env_reads = None;
        context
    }

    fn record_env_read(&mut self, read: EnvMask) {
        if let Some(reads) = self.env_reads.as_deref_mut() {
            *reads |= read;
        }
    }

    pub(crate) fn geometry_environment(&self) -> GeometryEnvironment {
        GeometryEnvironment::from_env(self.env, self.overrides)
    }

    pub fn with_viewport_size(mut self, viewport_size: [f32; 2]) -> Self {
        self.env.viewport_size = viewport_size;
        self.overrides.insert(EnvMask::VIEWPORT_SIZE);
        self
    }

    pub fn with_dpi(mut self, dpi: f64) -> Self {
        self.env.dpi = dpi;
        self.overrides.insert(EnvMask::DPI);
        self
    }

    pub fn with_frame_time(mut self, frame_time: Instant) -> Self {
        self.env.frame_time = frame_time;
        self.overrides.insert(EnvMask::FRAME_TIME);
        self
    }
}

impl Context<'_> {
    // --- Window & Metrics ---

    pub fn viewport_size(&mut self) -> [f32; 2] {
        self.record_env_read(EnvMask::VIEWPORT_SIZE);
        self.env.viewport_size
    }

    pub fn dpi(&mut self) -> f64 {
        self.record_env_read(EnvMask::DPI);
        self.env.dpi
    }

    pub fn scale_factor(&mut self) -> f32 {
        self.dpi() as f32
    }

    pub fn frame_time(&mut self) -> Instant {
        self.record_env_read(EnvMask::FRAME_TIME);
        self.env.frame_time
    }

    // --- Cursor ---

    pub fn set_cursor_icon(&mut self, icon: CursorIcon) {
        if let Some(platform) = self.platform.as_deref_mut() {
            platform.set_cursor_icon(icon);
        }
    }

    pub fn cursor_icon(&self) -> CursorIcon {
        self.platform
            .as_deref()
            .map_or(CursorIcon::Default, PlatformState::cursor_icon)
    }

    // --- IME ---

    pub fn set_ime_allowed(&mut self, allowed: bool) {
        if let Some(platform) = self.platform.as_deref_mut() {
            platform.set_ime_allowed(allowed);
        }
    }

    pub fn is_ime_allowed(&self) -> bool {
        self.platform
            .as_deref()
            .is_some_and(PlatformState::is_ime_allowed)
    }

    pub fn set_ime_cursor_area(&mut self, position: [f32; 2], size: [f32; 2]) {
        if let Some(platform) = self.platform.as_deref_mut() {
            platform.set_ime_cursor_area(position, size);
        }
    }

    pub fn ime_cursor_area(&self) -> Option<([f32; 2], [f32; 2])> {
        self.platform
            .as_deref()
            .and_then(PlatformState::ime_cursor_area)
    }

    // --- Clipboard ---

    /// Lazily initializes and returns the system clipboard handle.
    pub fn clipboard(&self) -> &Clipboard {
        self.services.clipboard()
    }

    // --- Shared Resources ---

    pub fn insert_resource<R: Any + Send + Sync>(&mut self, resource: R) -> Arc<R> {
        self.services.insert_resource(resource)
    }

    pub fn resource<R: Any + Send + Sync>(&self) -> Option<Arc<R>> {
        self.services.resource()
    }

    pub fn get_or_init_resource<R: Any + Send + Sync>(
        &mut self,
        init: impl FnOnce() -> R,
    ) -> Arc<R> {
        self.services.get_or_init_resource(init)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::Services;
    use matcha_window::headless_interface::HeadlessEventLoop;
    use matcha_window::window::{Window, WindowConfig as OsWindowConfig};

    #[test]
    fn child_geometry_inputs_follow_widget_overrides_across_reborrows() {
        let mut services = Services::new();
        let time = Instant::now();
        let env = FrameEnv::default()
            .with_dpi(1.5)
            .with_viewport_size([80.0, 60.0])
            .with_frame_time(time);
        let (platform, shared) = services.parts_mut();
        let mut root = Context::new(env, Some(platform), shared);
        let inherited = root.geometry_environment();

        let ((), reads) = root.observe_env_reads(|ctx| {
            let mut child = ctx.reborrow().with_dpi(1.5);
            let dpi = child.geometry_environment();
            assert!(dpi.matches(&inherited, EnvMask::all()));
            assert_eq!(child.unobserved().geometry_environment(), dpi);
            assert_ne!(child.reborrow().with_dpi(2.0).geometry_environment(), dpi);
            let viewport = child
                .reborrow()
                .with_viewport_size([80.0, 60.0])
                .geometry_environment();
            assert_ne!(viewport, dpi);
            assert_ne!(
                child
                    .reborrow()
                    .with_frame_time(time)
                    .geometry_environment(),
                dpi
            );
            assert_eq!(child.geometry_environment(), dpi);
        });
        assert!(reads.is_empty());
        assert_eq!(root.geometry_environment(), inherited);
    }

    #[test]
    fn scopes_borrow_services_and_preserve_resource_updates_after_returning() {
        let mut services = Services::new();
        let original = services.insert_resource(String::from("original"));
        {
            let env = FrameEnv::default().with_dpi(1.5);
            let (platform, shared) = services.parts_mut();
            let mut parent = Context::new(env, Some(platform), shared);
            {
                let mut child = parent.reborrow().with_dpi(2.0);
                assert_eq!(Arc::strong_count(&original), 2);
                assert!(Arc::ptr_eq(&child.resource::<String>().unwrap(), &original));
                child.insert_resource(String::from("replacement"));
                child.set_cursor_icon(CursorIcon::Text);
                let initialized = child.get_or_init_resource(|| vec![1_u32, 2]);
                let mut nested = child.reborrow();
                assert!(Arc::ptr_eq(
                    &nested.get_or_init_resource::<Vec<u32>>(|| panic!("already initialized")),
                    &initialized,
                ));
                nested.set_ime_allowed(true);
            }
            assert_eq!(parent.dpi(), 1.5);
            assert_eq!(parent.cursor_icon(), CursorIcon::Text);
            assert!(parent.is_ime_allowed());
        }
        assert_eq!(&*services.resource::<String>().unwrap(), "replacement");
        assert_eq!(&*original, "original");
        assert_eq!(Arc::strong_count(&original), 1);
        assert_eq!(&*services.resource::<Vec<u32>>().unwrap(), &[1, 2]);
    }

    #[test]
    fn platform_state_persists_across_contexts_and_flushes_pending_changes() {
        let event_loop = HeadlessEventLoop::new();
        let window = Window::new(&OsWindowConfig::default(), &event_loop).unwrap();
        let mut services = Services::new();
        let area = ([10.0, 20.0], [30.0, 40.0]);
        {
            let (platform, shared) = services.parts_mut();
            let mut ctx = Context::new(FrameEnv::default(), Some(platform), shared);
            ctx.set_cursor_icon(CursorIcon::Text);
            ctx.set_ime_allowed(true);
            ctx.set_ime_cursor_area(area.0, area.1);
            assert_eq!(ctx.cursor_icon(), CursorIcon::Text);
            assert!(ctx.is_ime_allowed());
        }

        assert!(!services.platform().pushed_ime_allowed());
        services.sync_to_window(&window);
        assert_eq!(services.platform().pushed_cursor_icon(), CursorIcon::Text);
        assert!(services.platform().pushed_ime_allowed());
        assert_eq!(services.platform().pushed_ime_cursor_area(), Some(area));
        {
            let (platform, shared) = services.parts_mut();
            let ctx = Context::new(FrameEnv::default(), Some(platform), shared);
            assert!(ctx.is_ime_allowed());
            assert_eq!(ctx.ime_cursor_area(), Some(area));
        }
    }
}
