//! Live OS windows and their per-window metrics, callbacks, and platform state.

use std::any::TypeId;
use std::collections::{HashMap, HashSet};

use matcha_window::window::{Window as OsWindow, WindowId};
use plain_renderer::{PlainRendererConfig, RenderHistory};
use web_time::Instant;

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::dpi::{logical_size_from_physical, window_scale_factor};
use crate::env::{EnvMask, FrameEnv};
use crate::pass::WindowEnv;
use crate::pass::input::{InputPass, InputState};
use crate::provide::InheritedScope;
use crate::services::{PlatformState, SharedServices};
use crate::tree::Tree;
use crate::widget::Dirty;
use crate::window::config::WindowSpec;

pub struct WindowEntry {
    node: NodeId,
    window: OsWindow,
    spec: WindowSpec,
    renderer: PlainRendererConfig,
    history: RenderHistory,
    platform: PlatformState,
    input: InputState,
    // Logical viewport that the tree last applied to this window's caches.
    applied_viewport: [f32; 2],
    pending_changes: EnvMask,
    pending_inherited: HashSet<TypeId>,
    presented: Option<WindowEnv>,
    occluded: bool,
}

impl WindowEntry {
    pub fn node(&self) -> NodeId {
        self.node
    }

    pub fn window(&self) -> &OsWindow {
        &self.window
    }

    pub fn presentation_target(&mut self) -> (&OsWindow, &mut RenderHistory) {
        (&self.window, &mut self.history)
    }

    pub fn update(
        &mut self,
        spec: WindowSpec,
        resolve: impl FnOnce(Option<PlainRendererConfig>) -> PlainRendererConfig,
    ) {
        if self.spec.renderer != spec.renderer {
            self.renderer = resolve(spec.renderer);
        }
        spec.config.apply_updates(&self.spec.config, &self.window);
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

    pub fn note_inherited_change(&mut self, ty: TypeId) {
        self.pending_inherited.insert(ty);
    }

    fn logical_viewport(&self, scale: f64) -> [f32; 2] {
        logical_size_from_physical(self.window.inner_size(), scale)
    }

    pub fn check_viewport_changed(&self) -> bool {
        self.applied_viewport != self.logical_viewport(window_scale_factor(&self.window))
    }

    pub fn frame_env(&self, frame_time: Instant) -> FrameEnv {
        FrameEnv {
            viewport_size: self.logical_viewport(window_scale_factor(&self.window)),
            frame_time,
        }
    }

    /// Consume notifications and compare the actual inputs of the upcoming pass. A queued
    /// resize or scale notification may describe an older state than the live window.
    pub fn apply_env_changes(&mut self, tree: &mut Tree, env: FrameEnv) -> (EnvMask, Dirty) {
        let mut dirty = Dirty::empty();
        for ty in self.pending_inherited.drain() {
            dirty |= tree.invalidate_inherited_in_scope(self.node, ty);
        }
        let mut changes = std::mem::take(&mut self.pending_changes);
        if self.applied_viewport != env.viewport_size {
            changes |= EnvMask::VIEWPORT_SIZE;
            self.applied_viewport = env.viewport_size;
        }
        (changes, dirty)
    }

    pub fn widget_context<'a>(
        &'a mut self,
        env: FrameEnv,
        shared: &'a mut SharedServices,
    ) -> Context<'a> {
        self.input
            .widget_context(Context::new(env, Some(&self.platform), shared))
    }

    fn sync_platform(&mut self) {
        self.platform.sync_to_window(&self.window);
    }

    pub fn platform(&self) -> &PlatformState {
        &self.platform
    }

    pub fn drawable(&mut self) -> Option<&mut OsWindow> {
        let drawable = !self.occluded && !self.window.inner_size().contains(&0);
        drawable.then_some(&mut self.window)
    }

    pub fn set_occluded(&mut self, occluded: bool) {
        self.occluded = occluded;
        if !occluded {
            self.window.request_redraw();
        }
    }

    pub fn has_frame(&self) -> bool {
        self.presented.is_some()
    }

    pub fn clear_frame(&mut self) {
        self.presented = None;
    }

    pub fn end_frame(&mut self, env: WindowEnv) {
        self.presented = Some(env);
    }

    pub fn snapshot(&self, tree: &Tree, frame_time: Instant) -> WindowEnv {
        let scale = window_scale_factor(&self.window);
        let viewport_size = self.logical_viewport(scale);
        let renderer = self.renderer;
        let mut depth = self.spec.depth;
        depth.test = renderer.depth_test;
        WindowEnv {
            sample_count: renderer.sample_count,
            cameras: crate::layer::Cameras::resolve(
                self.spec.cameras.as_deref(),
                viewport_size,
                depth,
            ),
            scale,
            layout_depth: self.spec.layout_depth,
            depth,
            frame: FrameEnv {
                viewport_size,
                frame_time,
            },
            inherited: InheritedScope::resolve_ancestors(tree, self.node),
        }
    }

    pub fn run_input(
        &mut self,
        tree: &mut Tree,
        services: &mut SharedServices,
        now: Instant,
        run: impl FnOnce(InputPass<'_>) -> Dirty,
    ) -> Dirty {
        // Focus events and low-level passes can precede the first presentation.
        let mut env = self
            .presented
            .clone()
            .unwrap_or_else(|| self.snapshot(tree, now));
        env.frame.frame_time = now;
        let dirty = run(InputPass {
            root: tree
                .node_ref(self.node)
                .and_then(|node| node.child_ids().next()),
            tree,
            env,
            platform: &mut self.platform,
            services,
            state: &mut self.input,
        });
        // Routing already drained focus. Only publish the resulting changes here.
        if !dirty.is_empty() {
            self.window.request_redraw();
        }
        self.sync_platform();
        dirty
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
        renderer: PlainRendererConfig,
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
                renderer,
                history: RenderHistory::default(),
                platform: PlatformState::default(),
                input: InputState::default(),
                applied_viewport,
                pending_changes: EnvMask::empty(),
                pending_inherited: HashSet::new(),
                presented: None,
                occluded: false,
            })
            .into_mut()
    }

    pub fn unregister(&mut self, id: WindowId) -> Option<(NodeId, WindowSpec)> {
        self.entries
            .remove(&id)
            .map(|entry| (entry.node, entry.spec))
    }

    pub fn remove_node(&mut self, node: NodeId) -> Option<WindowSpec> {
        let id = self.entry_for_node_mut(node)?.window().id();
        self.entries.remove(&id).map(|entry| entry.spec)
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

    pub fn entries_mut(&mut self) -> impl Iterator<Item = &mut WindowEntry> {
        self.entries.values_mut()
    }

    pub fn destroy_surfaces(&mut self) {
        for entry in self.entries.values_mut() {
            entry.window.destroy_surface();
            entry.history = RenderHistory::default();
            entry.clear_frame();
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
