//! Live OS windows and their per-window metrics, callbacks, and platform state.

use std::collections::HashMap;
use std::sync::Arc;

use matcha_window::window::{Window as OsWindow, WindowId};
use web_time::Instant;

use crate::arena::Id as NodeId;
use crate::env::{EnvMask, FrameEnv};
use crate::pass::input::InputState;
use crate::services::PlatformState;
use crate::window::config::CloseHandler;

pub(crate) fn normalize_scale_factor(scale_factor: f64) -> f64 {
    if scale_factor.is_finite() && scale_factor > 0.0 {
        scale_factor
    } else {
        1.0
    }
}

pub(crate) fn window_scale_factor(window: &OsWindow) -> f64 {
    normalize_scale_factor(window.dpi())
}

pub(crate) fn logical_size_from_physical(physical_size: [u32; 2], scale_factor: f64) -> [f32; 2] {
    let scale = normalize_scale_factor(scale_factor);
    [
        (f64::from(physical_size[0]) / scale) as f32,
        (f64::from(physical_size[1]) / scale) as f32,
    ]
}

pub(crate) struct WindowEntry {
    node: NodeId,
    window: OsWindow,
    on_close_requested: Option<Arc<CloseHandler>>,
    platform: PlatformState,
    input: InputState,
    // Logical viewport that the tree last applied to this window's caches.
    applied_viewport: [f32; 2],
    pending_changes: EnvMask,
}

impl WindowEntry {
    pub fn node(&self) -> NodeId {
        self.node
    }

    pub fn window(&self) -> &OsWindow {
        &self.window
    }

    #[cfg(test)]
    pub fn platform_mut(&mut self) -> &mut PlatformState {
        &mut self.platform
    }

    pub fn set_close_handler(&mut self, handler: Option<Arc<CloseHandler>>) {
        self.on_close_requested = handler;
    }

    pub fn close_requested(&self) {
        if let Some(callback) = &self.on_close_requested {
            callback();
        }
    }

    pub fn note_env_change(&mut self, changed: EnvMask) {
        self.pending_changes |= changed;
    }

    pub fn logical_viewport(&self) -> [f32; 2] {
        logical_size_from_physical(self.window.inner_size(), window_scale_factor(&self.window))
    }

    pub fn check_viewport_changed(&self) -> bool {
        self.applied_viewport != self.logical_viewport()
    }

    pub fn frame_env(&self, frame_time: Instant) -> FrameEnv {
        FrameEnv::default()
            .with_viewport_size(self.logical_viewport())
            .with_frame_time(frame_time)
    }

    /// Consume notifications and compare the actual inputs of the upcoming pass. A queued
    /// resize or scale notification may describe an older state than the live window.
    pub fn prepare_pass(
        &mut self,
        frame_time: Instant,
    ) -> (FrameEnv, EnvMask, &mut PlatformState, &mut InputState) {
        let viewport = self.logical_viewport();
        let mut changes = std::mem::take(&mut self.pending_changes);
        if self.applied_viewport != viewport {
            changes |= EnvMask::VIEWPORT_SIZE;
            self.applied_viewport = viewport;
        }
        let env = FrameEnv::default()
            .with_viewport_size(viewport)
            .with_frame_time(frame_time);
        (env, changes, &mut self.platform, &mut self.input)
    }

    pub fn platform_and_input_mut(&mut self) -> (&mut PlatformState, &mut InputState) {
        (&mut self.platform, &mut self.input)
    }

    pub fn sync_platform(&mut self) {
        self.platform.sync_to_window(&self.window);
    }

    #[cfg(test)]
    pub fn platform(&self) -> &PlatformState {
        &self.platform
    }
}

#[derive(Default)]
pub(crate) struct WindowManager {
    entries: HashMap<WindowId, WindowEntry>,
}

impl WindowManager {
    pub fn register(
        &mut self,
        node: NodeId,
        window: OsWindow,
        on_close_requested: Option<Arc<CloseHandler>>,
    ) -> WindowId {
        let id = window.id();
        debug_assert!(self.entry_for_node_mut(node).is_none());
        let applied_viewport =
            logical_size_from_physical(window.inner_size(), window_scale_factor(&window));
        self.entries.insert(
            id,
            WindowEntry {
                node,
                window,
                on_close_requested,
                platform: PlatformState::default(),
                input: InputState::default(),
                applied_viewport,
                pending_changes: EnvMask::empty(),
            },
        );
        id
    }

    pub fn unregister(&mut self, id: WindowId) -> Option<NodeId> {
        self.entries.remove(&id).map(|entry| entry.node)
    }

    pub fn remove_node(&mut self, node: NodeId) {
        if let Some(id) = self
            .entries
            .values()
            .find(|entry| entry.node == node)
            .map(|entry| entry.window.id())
        {
            self.entries.remove(&id);
        }
    }

    pub fn entry_mut(&mut self, id: WindowId) -> Option<&mut WindowEntry> {
        self.entries.get_mut(&id)
    }

    pub fn entry_for_node_mut(&mut self, node: NodeId) -> Option<&mut WindowEntry> {
        self.entries.values_mut().find(|entry| entry.node == node)
    }

    pub fn ids(&self) -> Vec<WindowId> {
        self.entries.keys().copied().collect()
    }

    pub fn window(&self, id: WindowId) -> Option<&OsWindow> {
        self.entries.get(&id).map(|entry| &entry.window)
    }

    pub fn live_windows_mut(
        &mut self,
    ) -> impl Iterator<Item = (&mut OsWindow, &mut PlatformState)> {
        self.entries
            .values_mut()
            .map(|entry| (&mut entry.window, &mut entry.platform))
    }

    pub fn sync_to_window(&mut self, id: WindowId) {
        if let Some(entry) = self.entries.get_mut(&id) {
            entry.sync_platform();
        }
    }

    #[cfg(test)]
    pub fn node(&self, id: WindowId) -> Option<NodeId> {
        self.entries.get(&id).map(WindowEntry::node)
    }

    #[cfg(test)]
    pub fn entry(&self, id: WindowId) -> Option<&WindowEntry> {
        self.entries.get(&id)
    }

    #[cfg(test)]
    pub fn window_for_node(&self, node: NodeId) -> Option<&OsWindow> {
        self.entries
            .values()
            .find(|entry| entry.node == node)
            .map(|entry| &entry.window)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_normalization_and_logical_size_conversion_handle_valid_and_invalid_scales() {
        assert_eq!(normalize_scale_factor(1.0), 1.0);
        assert_eq!(normalize_scale_factor(1.5), 1.5);
        assert_eq!(normalize_scale_factor(2.0), 2.0);
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(normalize_scale_factor(invalid), 1.0);
            assert_eq!(logical_size_from_physical([100, 80], invalid), [100.0, 80.0]);
        }
        assert_eq!(logical_size_from_physical([300, 150], 1.5), [200.0, 100.0]);
        assert_eq!(logical_size_from_physical([800, 600], 2.0), [400.0, 300.0]);
    }
}
