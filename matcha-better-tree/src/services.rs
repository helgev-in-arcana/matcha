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

use super::app::window_manager::{normalize_scale_factor, window_scale_factor};
use crate::pass::input::InputState;

pub(crate) fn scale_ime_cursor_area(
    position: [f32; 2],
    size: [f32; 2],
    scale_factor: f64,
) -> ([f32; 2], [f32; 2]) {
    let scale = normalize_scale_factor(scale_factor) as f32;
    (
        [position[0] * scale, position[1] * scale],
        [size[0] * scale, size[1] * scale],
    )
}

#[derive(Default)]
pub(crate) struct PlatformState {
    cursor_icon: Synced<CursorIcon>,
    ime_allowed: Synced<bool>,
    // Logical IME cursor area authored by widgets.
    ime_cursor_area: Option<([f32; 2], [f32; 2])>,
    // Last physical IME cursor area pushed to the OS window (to re-push when DPI changes).
    pushed_ime_cursor_area: Option<([f32; 2], [f32; 2])>,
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
        self.ime_cursor_area
    }

    pub fn set_ime_cursor_area(&mut self, position: [f32; 2], size: [f32; 2]) {
        self.ime_cursor_area = Some((position, size));
    }

    pub fn clear_ime_cursor_area(&mut self) {
        self.ime_cursor_area = None;
    }

    pub(crate) fn take_ime_cursor_area_push(
        &mut self,
        allowed_changed: bool,
        scale_factor: f64,
    ) -> Option<([f32; 2], [f32; 2])> {
        if !self.ime_allowed.get() {
            return None;
        }
        let (pos, size) = self.ime_cursor_area?;
        let physical = scale_ime_cursor_area(pos, size, scale_factor);
        if !allowed_changed && self.pushed_ime_cursor_area == Some(physical) {
            return None;
        }
        self.pushed_ime_cursor_area = Some(physical);
        Some(physical)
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

        if let Some((pos, size)) =
            self.take_ime_cursor_area_push(allowed_changed, window_scale_factor(window))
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

    pub(crate) fn parts_mut(&mut self) -> (&mut PlatformState, &mut SharedServices) {
        (&mut self.platform, &mut self.shared)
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ime_cursor_area_stays_logical_and_repushes_physical_coords_when_dpi_changes() {
        let mut platform = PlatformState::default();
        platform.set_ime_cursor_area([10.0, 20.0], [30.0, 40.0]);
        assert_eq!(platform.ime_cursor_area(), Some(([10.0, 20.0], [30.0, 40.0])));
        // Disabled IME does not emit updates.
        assert_eq!(platform.take_ime_cursor_area_push(false, 1.0), None);

        platform.set_ime_allowed(true);
        assert_eq!(
            platform.take_ime_cursor_area_push(true, 1.0),
            Some(([10.0, 20.0], [30.0, 40.0]))
        );
        assert_eq!(
            platform.pushed_ime_cursor_area(),
            Some(([10.0, 20.0], [30.0, 40.0]))
        );
        // Same scale and area: no duplicate push.
        assert_eq!(platform.take_ime_cursor_area_push(false, 1.0), None);

        // Scale factor changes without the widget re-setting IME coordinates: re-pushes physical coords.
        assert_eq!(
            platform.take_ime_cursor_area_push(false, 2.0),
            Some(([20.0, 40.0], [60.0, 80.0]))
        );
        assert_eq!(
            platform.pushed_ime_cursor_area(),
            Some(([20.0, 40.0], [60.0, 80.0]))
        );
        // Stored logical value remains unscaled.
        assert_eq!(platform.ime_cursor_area(), Some(([10.0, 20.0], [30.0, 40.0])));
        // Non-finite scale falls back to 1.0 and detects the mismatch.
        assert_eq!(
            platform.take_ime_cursor_area_push(false, f64::NAN),
            Some(([10.0, 20.0], [30.0, 40.0]))
        );
    }
}
