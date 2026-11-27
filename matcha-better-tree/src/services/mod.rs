//! Standalone application services facade and internal platform/shared-service primitives.

pub(crate) mod platform;

pub(crate) use platform::{PlatformState, SharedServices};

use std::any::Any;
use std::sync::Arc;

use matcha_window::clipboard::Clipboard;
use matcha_window::window::{CursorIcon, Window};

use crate::pass::input::InputState;

/// Persistent application services passed into [`Tree`](crate::tree::Tree) passes.
/// Reuse the same `Services` across frames to retain clipboard handles, shared resources,
/// and standalone cursor/IME/pointer state.
#[derive(Default)]
pub struct Services {
    platform: PlatformState,
    shared: SharedServices,
    input: InputState,
}

impl Services {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clipboard(&self) -> &Clipboard {
        self.shared.clipboard()
    }

    pub fn insert_resource<R: Any + Send + Sync>(&mut self, resource: R) -> Arc<R> {
        self.shared.insert_resource(resource)
    }

    pub fn resource<R: Any + Send + Sync>(&self) -> Option<Arc<R>> {
        self.shared.resource()
    }

    pub fn get_or_init_resource<R: Any + Send + Sync>(
        &mut self,
        init: impl FnOnce() -> R,
    ) -> Arc<R> {
        self.shared.get_or_init_resource(init)
    }

    pub fn cursor_icon(&self) -> CursorIcon {
        self.platform.cursor_icon()
    }

    pub fn is_ime_allowed(&self) -> bool {
        self.platform.is_ime_allowed()
    }

    pub fn ime_cursor_area(&self) -> Option<([f32; 2], [f32; 2])> {
        self.platform.ime_cursor_area()
    }

    /// Flush standalone cursor and IME state changes to an externally managed OS window.
    pub fn sync_to_window(&mut self, window: &Window) {
        self.platform.sync_to_window(window);
    }

    pub(crate) fn parts(&mut self) -> (&PlatformState, &mut SharedServices) {
        (&self.platform, &mut self.shared)
    }

    pub(crate) fn input_parts_mut(
        &mut self,
    ) -> (&mut PlatformState, &mut SharedServices, &mut InputState) {
        (&mut self.platform, &mut self.shared, &mut self.input)
    }

    #[cfg(test)]
    pub(crate) fn platform(&self) -> &PlatformState {
        &self.platform
    }

    #[cfg(test)]
    pub(crate) fn platform_mut(&mut self) -> &mut PlatformState {
        &mut self.platform
    }
}
