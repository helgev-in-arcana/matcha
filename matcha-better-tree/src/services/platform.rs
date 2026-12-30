//! Cursor and IME settings for a single host window, including the last values issued to the OS.

use matcha_window::window::{CursorIcon, Window};

use crate::dpi::{scale_ime_cursor_area, window_scale_factor};
use crate::metrics::ScreenRect;

#[derive(Default)]
pub struct PlatformState {
    cursor_icon: CursorIcon,
    /// When `Some`, a focused widget accepts IME with its caret rectangle in window-logical pixels.
    ime: Option<ScreenRect>,
    pushed_cursor_icon: CursorIcon,
    pushed_ime_allowed: bool,
    // Last physical IME cursor area pushed to the OS window (to re-push when DPI changes).
    pushed_ime_cursor_area: Option<ScreenRect>,
}

impl PlatformState {
    pub fn cursor_icon(&self) -> CursorIcon {
        self.cursor_icon
    }

    pub fn set_cursor_icon(&mut self, icon: CursorIcon) {
        self.cursor_icon = icon;
    }

    pub fn is_ime_allowed(&self) -> bool {
        self.ime.is_some()
    }

    pub fn set_ime(&mut self, ime: Option<ScreenRect>) {
        self.ime = ime;
    }

    pub fn ime_cursor_area(&self) -> Option<ScreenRect> {
        self.ime
    }

    pub fn take_ime_cursor_area_push(
        &mut self,
        allowed_changed: bool,
        scale_factor: f64,
    ) -> Option<ScreenRect> {
        let area = self.ime_cursor_area()?;
        let physical = scale_ime_cursor_area(area, scale_factor);
        if !allowed_changed && self.pushed_ime_cursor_area == Some(physical) {
            return None;
        }
        self.pushed_ime_cursor_area = Some(physical);
        Some(physical)
    }

    /// Apply pending platform changes and remember which values were issued.
    pub fn sync_to_window(&mut self, window: &Window) {
        if self.cursor_icon != self.pushed_cursor_icon {
            self.pushed_cursor_icon = self.cursor_icon;
            window.set_cursor_icon(self.cursor_icon);
        }

        let allowed = self.is_ime_allowed();
        let allowed_changed = self.pushed_ime_allowed != allowed;
        if allowed_changed {
            self.pushed_ime_allowed = allowed;
            window.set_ime_allowed(allowed);
        }

        if let Some(area) =
            self.take_ime_cursor_area_push(allowed_changed, window_scale_factor(window))
        {
            window.set_ime_cursor_area(area.position, area.size);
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
    pub fn pushed_ime_cursor_area(&self) -> Option<ScreenRect> {
        self.pushed_ime_cursor_area
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ime_cursor_area_stays_logical_and_repushes_physical_coords_when_dpi_changes() {
        let mut platform = PlatformState::default();
        let logical = ScreenRect {
            position: [10.0, 20.0],
            size: [30.0, 40.0],
        };
        let physical_2x = ScreenRect {
            position: [20.0, 40.0],
            size: [60.0, 80.0],
        };
        // Disabled IME does not emit updates.
        assert_eq!(platform.take_ime_cursor_area_push(false, 1.0), None);

        platform.set_ime(Some(logical));
        assert_eq!(
            platform.take_ime_cursor_area_push(true, 1.0),
            Some(logical)
        );
        assert_eq!(platform.pushed_ime_cursor_area(), Some(logical));
        // Same scale and area: no duplicate push.
        assert_eq!(platform.take_ime_cursor_area_push(false, 1.0), None);

        // Scale factor changes without the widget re-setting IME coordinates: re-pushes physical coords.
        assert_eq!(
            platform.take_ime_cursor_area_push(false, 2.0),
            Some(physical_2x)
        );
        assert_eq!(platform.pushed_ime_cursor_area(), Some(physical_2x));
        // Stored logical value remains unscaled.
        assert_eq!(platform.ime_cursor_area(), Some(logical));
        // Non-finite scale falls back to 1.0 and detects the mismatch.
        assert_eq!(
            platform.take_ime_cursor_area_push(false, f64::NAN),
            Some(logical)
        );
    }
}
