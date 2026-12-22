//! Pairs the retained Tree with OS windows and persistent application services.

use matcha_window::event::device_event::DeviceEvent;
use matcha_window::event::window_event::WindowEvent;
use matcha_window::window::{Window as OsWindow, WindowError, WindowId};
use render_interface::Scene;
use web_time::Instant;

use super::window_manager::{WindowEntry, WindowManager};
use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::dpi::{scale_device_event_to_logical, window_scale_factor};
use crate::env::{EnvMask, FrameEnv};
use crate::pass::input::{input_subtree, sync_input_state_subtree, window_focus_changed_subtree};
use crate::pass::layout::layout_subtree;
use crate::pass::poll::{PollSummary, poll_subtree};
use crate::pass::render::{RenderError, render_subtree};
use crate::services::SharedServices;
use crate::tree::Tree;
use crate::tree::reconcile::host::ReconcileHost;
use crate::widget::{Dirty, InputEffect, View};
use crate::window::config::{WindowConfig, WindowSpec};

#[derive(Default)]
pub struct WindowedUi {
    tree: Tree,
    windows: WindowManager,
    shared: SharedServices,
}

struct WindowedReconcile<'a> {
    windows: &'a mut WindowManager,
    shared: &'a mut SharedServices,
    scope_stack: Vec<WindowId>,
    open_window: &'a mut dyn FnMut(&WindowConfig) -> Result<OsWindow, WindowError>,
    first_error: Option<WindowError>,
}

impl ReconcileHost for WindowedReconcile<'_> {
    fn widget_context(&mut self, env: FrameEnv) -> Context<'_> {
        if let Some(&id) = self.scope_stack.last() {
            let (platform, input) = self
                .windows
                .entry_mut(id)
                .expect("active window scope must be registered")
                .platform_and_input_mut();
            let focused = input.focused_node();
            Context::new(env, Some(platform), self.shared)
                .with_focus_slot(input.pending_focus_mut())
                .with_focused_node(focused)
        } else {
            Context::new(env, None, self.shared)
        }
    }

    fn enter_window(
        &mut self,
        node: NodeId,
        spec: &WindowSpec,
        frame_time: Instant,
    ) -> Option<FrameEnv> {
        let entry = if let Some(entry) = self.windows.entry_for_node_mut(node) {
            spec.config.apply_updates(entry.window());
            entry.window().request_redraw();
            entry.set_close_handler(spec.on_close_requested.clone());
            entry
        } else {
            let window = match (self.open_window)(&spec.config) {
                Ok(window) => window,
                Err(error) => {
                    self.first_error.get_or_insert(error);
                    return None;
                }
            };
            window.request_redraw();
            self.windows
                .register(node, window, spec.on_close_requested.clone())
        };
        self.scope_stack.push(entry.window().id());
        Some(entry.frame_env(frame_time))
    }

    fn leave_window(&mut self) {
        let popped = self.scope_stack.pop();
        debug_assert!(popped.is_some());
    }

    fn remove_window(&mut self, node: NodeId) {
        self.windows.remove_node(node);
    }

    fn on_window_invalidated(&mut self, node: NodeId, dirty: Dirty) {
        if !dirty.is_empty()
            && let Some(entry) = self.windows.entry_for_node_mut(node)
        {
            entry.note_dirty(dirty);
            entry.window().request_redraw();
        }
    }
}

impl WindowedUi {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn try_update<V: View>(
        &mut self,
        view: &V,
        frame_time: Instant,
        open_window: &mut dyn FnMut(&WindowConfig) -> Result<OsWindow, WindowError>,
    ) -> Result<(), WindowError> {
        let mut host = WindowedReconcile {
            windows: &mut self.windows,
            shared: &mut self.shared,
            scope_stack: Vec::new(),
            open_window,
            first_error: None,
        };
        let env = FrameEnv::default().with_frame_time(frame_time);
        self.tree.reconcile_with(view, env, false, &mut host);
        host.first_error.map_or(Ok(()), Err)
    }

    pub fn clear(&mut self) {
        self.tree.clear_with(|id| self.windows.remove_node(id));
    }

    pub fn window_ids(&self) -> Vec<WindowId> {
        self.windows.ids()
    }

    pub fn window(&self, id: WindowId) -> Option<&OsWindow> {
        self.windows.window(id)
    }

    pub fn for_each_window_mut(&mut self, f: impl FnMut(&mut OsWindow)) {
        self.windows.for_each_window_mut(f);
    }

    pub fn sync_window_platform(&mut self, id: WindowId) {
        self.windows.sync_to_window(id);
    }

    pub fn sync_all_platforms(&mut self) {
        self.windows.sync_all_platforms();
    }

    /// Deliver a native window event. Unknown/deleted windows are ignored. Metric notifications
    /// request a redraw immediately and are coalesced until the next poll or direct window pass.
    pub fn window_event(&mut self, id: WindowId, event: &WindowEvent) -> Option<Dirty> {
        let entry = self.windows.entry_mut(id)?;
        let node_id = entry.node();
        let flags = match event {
            WindowEvent::CloseRequested => {
                entry.close_requested();
                return Some(Dirty::empty());
            }
            WindowEvent::ScaleFactorChanged { .. } if !entry.check_viewport_changed() => {
                Dirty::empty()
            }
            WindowEvent::Resized { .. } | WindowEvent::ScaleFactorChanged { .. } => {
                entry.note_env_change(EnvMask::VIEWPORT_SIZE);
                Dirty::LAYOUT | Dirty::RENDER
            }
            WindowEvent::Theme(_) => {
                entry.window().request_redraw();
                self.tree.invalidate_caches_from(node_id, Dirty::RENDER);
                return Some(Dirty::RENDER);
            }
            WindowEvent::Focus(focused) => {
                let content = self.tree.window_content(node_id);
                let env = entry.frame_env(Instant::now());
                let (platform, input) = entry.platform_and_input_mut();
                let flags = window_focus_changed_subtree(
                    &mut self.tree,
                    content,
                    *focused,
                    env,
                    platform,
                    &mut self.shared,
                    input,
                );
                if !flags.is_empty() {
                    entry.window().request_redraw();
                }
                entry.sync_platform();
                return Some(flags);
            }
            _ => return Some(Dirty::empty()),
        };
        entry.window().request_redraw();
        Some(flags)
    }

    /// Release the destroyed OS window. The next declaration supplies fresh creation settings.
    pub fn window_destroyed(&mut self, id: WindowId) -> bool {
        let Some(node_id) = self.windows.unregister(id) else {
            return false;
        };
        self.tree
            .invalidate_caches_from(node_id, Dirty::LAYOUT | Dirty::RENDER);
        true
    }

    /// Poll one window's content before its measurement/layout/rendering passes.
    /// Nested native windows are polled separately.
    pub fn poll_window(&mut self, id: WindowId, frame_time: Instant) -> Option<PollSummary> {
        let entry = self.windows.entry_mut(id)?;
        let content = self.tree.window_content(entry.node());
        let (env, changed) = entry.begin_pass(frame_time);
        let pending_dirty = entry.take_pending_dirty();
        let (platform, input) = entry.platform_and_input_mut();
        let mut summary = poll_subtree(
            &mut self.tree,
            content,
            env,
            changed,
            platform,
            &mut self.shared,
            input,
        );
        summary.dirty |= pending_dirty;
        if changed.contains(EnvMask::VIEWPORT_SIZE)
            && self.tree.is_subtree_resized(content, env.bounds())
        {
            summary.dirty |= Dirty::LAYOUT;
        }
        Some(summary)
    }

    /// Lay out one native window's content in its own viewport, independently of parent placement.
    pub fn layout_window(&mut self, id: WindowId, frame_time: Instant) -> bool {
        let Some(entry) = self.windows.entry_mut(id) else {
            return false;
        };
        let (content, env) = prepare_content(&mut self.tree, entry, frame_time);
        entry.clear_pending_dirty(Dirty::LAYOUT);
        layout_subtree(
            &mut self.tree,
            content,
            env.bounds(),
            env,
            entry.platform(),
            &mut self.shared,
        );
        true
    }

    /// Build only this window's Scene. Nested native windows have separate passes.
    pub fn render_window(
        &mut self,
        id: WindowId,
        frame_time: Instant,
    ) -> Result<Option<Scene>, RenderError> {
        let Some(entry) = self.windows.entry_mut(id) else {
            return Ok(None);
        };
        let (content, env) = prepare_content(&mut self.tree, entry, frame_time);
        if self.tree.is_subtree_resized(content, env.bounds()) {
            return Err(RenderError::LayoutRequired);
        }
        let scene = render_subtree(
            &mut self.tree,
            content,
            env,
            entry.platform(),
            &mut self.shared,
        )?;
        entry.clear_pending_dirty(Dirty::RENDER);
        Ok(Some(scene))
    }

    /// Dispatch input inside one native window; bubbling ends at its content root.
    pub fn input_window(
        &mut self,
        id: WindowId,
        event: &DeviceEvent,
        frame_time: Instant,
    ) -> InputEffect {
        let Some(entry) = self.windows.entry_mut(id) else {
            return InputEffect::default();
        };
        let scale_factor = window_scale_factor(entry.window());
        let logical_event = scale_device_event_to_logical(event, scale_factor);
        let (content, env) = prepare_content(&mut self.tree, entry, frame_time);
        let (platform, input) = entry.platform_and_input_mut();
        input_subtree(
            &mut self.tree,
            content,
            &logical_event,
            env,
            platform,
            &mut self.shared,
            input,
        )
    }

    /// Re-synchronize pointer hover/active/capture state, validate and flush focus, and
    /// resolve declarative cursor and IME state after layout or tree changes.
    pub fn sync_input_state_window(&mut self, id: WindowId, frame_time: Instant) -> Dirty {
        let Some(entry) = self.windows.entry_mut(id) else {
            return Dirty::empty();
        };
        let (content, env) = prepare_content(&mut self.tree, entry, frame_time);
        let (platform, input) = entry.platform_and_input_mut();
        sync_input_state_subtree(
            &mut self.tree,
            content,
            env,
            platform,
            &mut self.shared,
            input,
        )
    }

    /// Flush focus requests raised by input or polling before scheduling redraw and syncing the OS.
    pub fn finish_window_update(&mut self, id: WindowId, frame_time: Instant, mut update: Dirty) {
        if self
            .windows
            .entry(id)
            .is_some_and(WindowEntry::has_pending_focus)
        {
            update |= self.sync_input_state_window(id, frame_time);
        }
        if let Some(entry) = self.windows.entry_mut(id) {
            if !update.is_empty() {
                entry.window().request_redraw();
            }
            entry.sync_platform();
        }
    }

    #[cfg(test)]
    pub fn tree(&self) -> &Tree {
        &self.tree
    }

    #[cfg(test)]
    pub fn tree_mut(&mut self) -> &mut Tree {
        &mut self.tree
    }

    #[cfg(test)]
    pub fn windows(&self) -> &WindowManager {
        &self.windows
    }

    #[cfg(test)]
    pub fn shared_services_mut(&mut self) -> &mut SharedServices {
        &mut self.shared
    }

    #[cfg(test)]
    pub fn measure_window_node(
        &mut self,
        id: WindowId,
        node: NodeId,
        constraints: crate::metrics::Constraints,
        frame_time: Instant,
    ) -> crate::metrics::Measured {
        let entry = self.windows.entry(id).expect("registered window");
        let env = entry.frame_env(frame_time);
        let inherited = crate::provide::InheritedScope::resolve_ancestors(&self.tree, node);
        let mut ctx = Context::new(env, Some(entry.platform()), &mut self.shared)
            .with_inherited(inherited);
        crate::pass::layout::ChildGeometry::default().measure(
            &mut self.tree,
            node,
            constraints,
            &mut ctx,
        )
    }
}

fn prepare_content(
    tree: &mut Tree,
    entry: &mut WindowEntry,
    frame_time: Instant,
) -> (NodeId, FrameEnv) {
    let content = tree.window_content(entry.node());
    let (env, changed) = entry.begin_pass(frame_time);
    tree.apply_env_changes_subtree(content, changed);
    (content, env)
}
