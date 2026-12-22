//! Live OS windows and their per-window metrics, callbacks, and platform state.

use std::collections::HashMap;
use std::sync::Arc;

use matcha_window::window::{Window as OsWindow, WindowId};
use web_time::Instant;

use crate::arena::Id as NodeId;
use crate::dpi::{logical_size_from_physical, window_scale_factor};
use crate::env::{EnvMask, FrameEnv};
use crate::pass::input::InputState;
use crate::services::PlatformState;
use crate::widget::Dirty;
use crate::window::config::CloseHandler;

pub struct WindowEntry {
    node: NodeId,
    window: OsWindow,
    on_close_requested: Option<Arc<CloseHandler>>,
    platform: PlatformState,
    input: InputState,
    // Logical viewport that the tree last applied to this window's caches.
    applied_viewport: [f32; 2],
    pending_changes: EnvMask,
    pending_dirty: Dirty,
}

impl WindowEntry {
    pub fn node(&self) -> NodeId {
        self.node
    }

    pub fn window(&self) -> &OsWindow {
        &self.window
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

    pub fn note_dirty(&mut self, dirty: Dirty) {
        self.pending_dirty |= dirty;
    }

    pub fn take_pending_dirty(&mut self) -> Dirty {
        std::mem::take(&mut self.pending_dirty)
    }

    pub fn clear_pending_dirty(&mut self, flags: Dirty) {
        self.pending_dirty.remove(flags);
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

    pub fn has_pending_focus(&self) -> bool {
        self.input.has_pending_focus()
    }

    pub fn sync_platform(&mut self) {
        self.platform.sync_to_window(&self.window);
    }

    pub fn platform(&self) -> &PlatformState {
        &self.platform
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
        on_close_requested: Option<Arc<CloseHandler>>,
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
                on_close_requested,
                platform: PlatformState::default(),
                input: InputState::default(),
                applied_viewport,
                pending_changes: EnvMask::empty(),
                pending_dirty: Dirty::empty(),
            })
            .into_mut()
    }

    pub fn unregister(&mut self, id: WindowId) -> Option<NodeId> {
        self.entries.remove(&id).map(|entry| entry.node)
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

    pub fn sync_to_window(&mut self, id: WindowId) {
        if let Some(entry) = self.entries.get_mut(&id) {
            entry.sync_platform();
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
