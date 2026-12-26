//! Live OS windows and their per-window metrics, callbacks, and platform state.

use std::collections::HashMap;

use matcha_window::window::{Window as OsWindow, WindowId};
use web_time::Instant;

use crate::arena::Id as NodeId;
use crate::dpi::{logical_size_from_physical, window_scale_factor};
use crate::env::{EnvMask, FrameEnv};
use crate::pass::input::InputState;
use crate::services::PlatformState;
use crate::window::config::WindowSpec;

pub struct WindowEntry {
    node: NodeId,
    window: OsWindow,
    spec: WindowSpec,
    platform: PlatformState,
    input: InputState,
    // Logical viewport that the tree last applied to this window's caches.
    applied_viewport: [f32; 2],
    pending_changes: EnvMask,
    presented_scale: Option<f64>,
    occluded: bool,
}

impl WindowEntry {
    pub fn node(&self) -> NodeId {
        self.node
    }

    pub fn window(&self) -> &OsWindow {
        &self.window
    }

    pub fn update(&mut self, spec: WindowSpec) {
        spec.config.apply_updates(&self.window);
        self.spec = spec;
    }

    pub fn close_requested(&self) {
        if let Some(callback) = &self.spec.on_close_requested {
            callback();
        }
    }

    pub fn note_env_change(&mut self, changed: EnvMask) {
        self.pending_changes |= changed;
    }

    fn logical_viewport(&self) -> [f32; 2] {
        logical_size_from_physical(self.window.inner_size(), window_scale_factor(&self.window))
    }

    pub fn check_viewport_changed(&self) -> bool {
        self.applied_viewport != self.logical_viewport()
    }

    pub fn frame_env(&self, frame_time: Instant) -> FrameEnv {
        FrameEnv {
            viewport_size: self.logical_viewport(),
            frame_time,
        }
    }

    /// Consume notifications and compare the actual inputs of the upcoming pass. A queued
    /// resize or scale notification may describe an older state than the live window.
    pub fn begin_pass(&mut self, frame_time: Instant) -> (FrameEnv, EnvMask) {
        let env = self.frame_env(frame_time);
        let mut changes = std::mem::take(&mut self.pending_changes);
        if self.applied_viewport != env.viewport_size {
            changes |= EnvMask::VIEWPORT_SIZE;
            self.applied_viewport = env.viewport_size;
        }
        (env, changes)
    }

    pub fn platform_and_input_mut(&mut self) -> (&mut PlatformState, &mut InputState) {
        (&mut self.platform, &mut self.input)
    }

    pub fn sync_platform(&mut self) {
        self.platform.sync_to_window(&self.window);
    }

    pub fn platform(&self) -> &PlatformState {
        &self.platform
    }

    pub fn is_drawable(&self) -> bool {
        !self.occluded && !self.window.inner_size().contains(&0)
    }

    pub fn set_occluded(&mut self, occluded: bool) {
        self.occluded = occluded;
        if !occluded {
            self.window.request_redraw();
        }
    }

    pub fn has_frame(&self) -> bool {
        self.presented_scale.is_some()
    }

    pub fn begin_frame(&mut self) {
        self.presented_scale = None;
    }

    pub fn end_frame(&mut self) {
        self.presented_scale = Some(window_scale_factor(&self.window));
    }

    pub fn input_scale_factor(&self) -> f64 {
        self.presented_scale
            .unwrap_or_else(|| window_scale_factor(&self.window))
    }
}

#[derive(Default)]
pub struct WindowManager {
    entries: HashMap<WindowId, WindowEntry>,
}

impl WindowManager {
    pub fn register(
        &mut self,
        node: NodeId,
        window: OsWindow,
        spec: WindowSpec,
    ) -> &mut WindowEntry {
        let id = window.id();
        debug_assert!(self.entry_for_node_mut(node).is_none());
        let applied_viewport =
            logical_size_from_physical(window.inner_size(), window_scale_factor(&window));
        self.entries
            .entry(id)
            .insert_entry(WindowEntry {
                node,
                window,
                spec,
                platform: PlatformState::default(),
                input: InputState::default(),
                applied_viewport,
                pending_changes: EnvMask::empty(),
                presented_scale: None,
                occluded: false,
            })
            .into_mut()
    }

    pub fn unregister(&mut self, id: WindowId) -> Option<(NodeId, WindowSpec)> {
        self.entries
            .remove(&id)
            .map(|entry| (entry.node, entry.spec))
    }

    pub fn remove_node(&mut self, node: NodeId) {
        self.entries.retain(|_, entry| entry.node != node);
    }

    pub fn entry(&self, id: WindowId) -> Option<&WindowEntry> {
        self.entries.get(&id)
    }

    pub fn entry_mut(&mut self, id: WindowId) -> Option<&mut WindowEntry> {
        self.entries.get_mut(&id)
    }

    pub fn entry_for_node_mut(&mut self, node: NodeId) -> Option<&mut WindowEntry> {
        self.entries.values_mut().find(|entry| entry.node == node)
    }

    #[cfg(test)]
    pub fn ids(&self) -> Vec<WindowId> {
        self.entries.keys().copied().collect()
    }

    pub fn window(&self, id: WindowId) -> Option<&OsWindow> {
        self.entries.get(&id).map(|entry| &entry.window)
    }

    pub fn for_each_window_mut(&mut self, mut f: impl FnMut(&mut OsWindow)) {
        for entry in self.entries.values_mut() {
            f(&mut entry.window);
        }
    }

    pub fn sync_all_platforms(&mut self) {
        for entry in self.entries.values_mut() {
            entry.sync_platform();
        }
    }

    #[cfg(test)]
    pub fn node(&self, id: WindowId) -> Option<NodeId> {
        self.entries.get(&id).map(WindowEntry::node)
    }

    #[cfg(test)]
    pub fn window_for_node(&self, node: NodeId) -> Option<&OsWindow> {
        self.entries
            .values()
            .find(|entry| entry.node == node)
            .map(|entry| &entry.window)
    }
}
