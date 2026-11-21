//! Application services shared across passes (clipboard, typed resources) and
//! per-scope OS platform state (cursor icon, IME settings).

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use matcha_window::clipboard::Clipboard;
use matcha_window::window::{CursorIcon, Window};

#[derive(Default)]
pub(crate) struct PlatformState {
    cursor_icon: CursorIcon,
    pushed_cursor_icon: CursorIcon,

    ime_allowed: bool,
    pushed_ime_allowed: bool,

    ime_cursor_area: Option<([f32; 2], [f32; 2])>,
    pushed_ime_cursor_area: Option<([f32; 2], [f32; 2])>,
}

impl PlatformState {
    pub fn cursor_icon(&self) -> CursorIcon {
        self.cursor_icon
    }

    pub fn set_cursor_icon(&mut self, icon: CursorIcon) {
        self.cursor_icon = icon;
    }

    pub fn is_ime_allowed(&self) -> bool {
        self.ime_allowed
    }

    pub fn set_ime_allowed(&mut self, allowed: bool) {
        self.ime_allowed = allowed;
    }

    pub fn ime_cursor_area(&self) -> Option<([f32; 2], [f32; 2])> {
        self.ime_cursor_area
    }

    pub fn set_ime_cursor_area(&mut self, position: [f32; 2], size: [f32; 2]) {
        self.ime_cursor_area = Some((position, size));
    }

    /// Apply pending platform changes and remember which values were issued.
    pub fn sync_to_window(&mut self, window: &Window) {
        if self.cursor_icon != self.pushed_cursor_icon {
            window.set_cursor_icon(self.cursor_icon);
            self.pushed_cursor_icon = self.cursor_icon;
        }

        let allowed_changed = self.ime_allowed != self.pushed_ime_allowed;
        let area_changed = self.ime_cursor_area != self.pushed_ime_cursor_area;

        if allowed_changed {
            window.set_ime_allowed(self.ime_allowed);
            self.pushed_ime_allowed = self.ime_allowed;
        }

        if self.ime_allowed
            && (allowed_changed || area_changed)
            && let Some((pos, size)) = self.ime_cursor_area
        {
            window.set_ime_cursor_area(pos, size);
            self.pushed_ime_cursor_area = self.ime_cursor_area;
        } else if !self.ime_allowed && area_changed {
            self.pushed_ime_cursor_area = self.ime_cursor_area;
        }
    }

    #[cfg(test)]
    pub fn pushed_cursor_icon(&self) -> CursorIcon {
        self.pushed_cursor_icon
    }

    #[cfg(test)]
    pub fn pushed_ime_allowed(&self) -> bool {
        self.pushed_ime_allowed
    }

    #[cfg(test)]
    pub fn pushed_ime_cursor_area(&self) -> Option<([f32; 2], [f32; 2])> {
        self.pushed_ime_cursor_area
    }
}

#[derive(Default)]
pub(crate) struct SharedServices {
    clipboard: OnceLock<Clipboard>,
    resources: HashMap<TypeId, Arc<dyn Any + Send + Sync>>,
}

impl SharedServices {
    pub fn clipboard(&self) -> &Clipboard {
        self.clipboard.get_or_init(Clipboard::new)
    }

    pub fn insert_resource<R: Any + Send + Sync>(&mut self, resource: R) -> Arc<R> {
        let arc = Arc::new(resource);
        self.resources.insert(
            TypeId::of::<R>(),
            Arc::clone(&arc) as Arc<dyn Any + Send + Sync>,
        );
        arc
    }

    pub fn resource<R: Any + Send + Sync>(&self) -> Option<Arc<R>> {
        self.resources
            .get(&TypeId::of::<R>())
            .and_then(|entry| Arc::clone(entry).downcast::<R>().ok())
    }

    pub fn get_or_init_resource<R: Any + Send + Sync>(
        &mut self,
        init: impl FnOnce() -> R,
    ) -> Arc<R> {
        let entry = self
            .resources
            .entry(TypeId::of::<R>())
            .or_insert_with(|| Arc::new(init()));
        Arc::clone(entry)
            .downcast::<R>()
            .expect("resource entry matches TypeId::of::<R>()")
    }
}

/// Persistent application services passed into [`Tree`](crate::tree::Tree) passes.
/// Reuse the same `Services` across frames to retain clipboard handles, shared resources,
/// and standalone cursor/IME state.
#[derive(Default)]
pub struct Services {
    platform: PlatformState,
    shared: SharedServices,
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

    pub(crate) fn parts_mut(&mut self) -> (&mut PlatformState, &mut SharedServices) {
        (&mut self.platform, &mut self.shared)
    }

    pub(crate) fn shared_mut(&mut self) -> &mut SharedServices {
        &mut self.shared
    }

    #[cfg(test)]
    pub(crate) fn platform(&self) -> &PlatformState {
        &self.platform
    }
}
