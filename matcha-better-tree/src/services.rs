//! Application services shared across passes (clipboard, typed resources) and
//! per-scope OS platform state (cursor icon, IME settings).

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use matcha_window::clipboard::Clipboard;
use matcha_window::window::{CursorIcon, Window};

#[derive(Default)]
struct Synced<T> {
    current: T,
    pushed: T,
}

impl<T: Copy + PartialEq> Synced<T> {
    fn get(&self) -> T {
        self.current
    }

    fn set(&mut self, value: T) {
        self.current = value;
    }

    fn take_change(&mut self) -> Option<T> {
        (self.current != self.pushed).then(|| {
            self.pushed = self.current;
            self.current
        })
    }

    #[cfg(test)]
    fn pushed(&self) -> T {
        self.pushed
    }
}

#[derive(Default)]
pub(crate) struct PlatformState {
    cursor_icon: Synced<CursorIcon>,
    ime_allowed: Synced<bool>,
    ime_cursor_area: Synced<Option<([f32; 2], [f32; 2])>>,
}

impl PlatformState {
    pub fn cursor_icon(&self) -> CursorIcon {
        self.cursor_icon.get()
    }

    pub fn set_cursor_icon(&mut self, icon: CursorIcon) {
        self.cursor_icon.set(icon);
    }

    pub fn is_ime_allowed(&self) -> bool {
        self.ime_allowed.get()
    }

    pub fn set_ime_allowed(&mut self, allowed: bool) {
        self.ime_allowed.set(allowed);
    }

    pub fn ime_cursor_area(&self) -> Option<([f32; 2], [f32; 2])> {
        self.ime_cursor_area.get()
    }

    pub fn set_ime_cursor_area(&mut self, position: [f32; 2], size: [f32; 2]) {
        self.ime_cursor_area.set(Some((position, size)));
    }

    /// Apply pending platform changes and remember which values were issued.
    pub fn sync_to_window(&mut self, window: &Window) {
        if let Some(icon) = self.cursor_icon.take_change() {
            window.set_cursor_icon(icon);
        }

        let allowed_changed = self.ime_allowed.take_change().is_some();
        if allowed_changed {
            window.set_ime_allowed(self.ime_allowed.get());
        }

        let area_changed = self.ime_cursor_area.take_change().is_some();
        if self.ime_allowed.get()
            && (allowed_changed || area_changed)
            && let Some((pos, size)) = self.ime_cursor_area.get()
        {
            window.set_ime_cursor_area(pos, size);
        }
    }

    #[cfg(test)]
    pub fn pushed_cursor_icon(&self) -> CursorIcon {
        self.cursor_icon.pushed()
    }

    #[cfg(test)]
    pub fn pushed_ime_allowed(&self) -> bool {
        self.ime_allowed.pushed()
    }

    #[cfg(test)]
    pub fn pushed_ime_cursor_area(&self) -> Option<([f32; 2], [f32; 2])> {
        self.ime_cursor_area.pushed()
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

    #[cfg(test)]
    pub(crate) fn platform(&self) -> &PlatformState {
        &self.platform
    }
}
