//! Pairs the retained Tree with OS windows and persistent application services.

use matcha_window::event::{device_event::DeviceEvent, window_event::WindowEvent};
use matcha_window::window::{Window as OsWindow, WindowError, WindowId};
use render_interface::Scene;
use web_time::Instant;

use super::window_manager::WindowManager;
use crate::arena::Id as NodeId;
use crate::env::{EnvMask, FrameEnv};
use crate::pass::input::input_subtree;
use crate::pass::layout::layout_subtree;
use crate::pass::poll::{PollSummary, poll_subtree};
use crate::pass::render::{RenderError, render_subtree};
use crate::services::{PlatformState, Services, SharedServices};
use crate::tree::Tree;
use crate::tree::reconcile::ReconcileHost;
use crate::widget::{InputResult, UpdateResult, View};
use crate::window::config::{WindowConfig, WindowSpec};

#[derive(Default)]
pub(crate) struct WindowedUi {
    tree: Tree,
    windows: WindowManager,
    services: Services,
}

struct WindowedReconcile<'a> {
    windows: &'a mut WindowManager,
    services: &'a mut Services,
    scope_stack: Vec<WindowId>,
    open_window: &'a mut dyn FnMut(&WindowConfig) -> Result<OsWindow, WindowError>,
    first_error: Option<WindowError>,
}

impl ReconcileHost for WindowedReconcile<'_> {
    fn context_parts(&mut self) -> (&mut PlatformState, &mut SharedServices) {
        match self.scope_stack.last().copied() {
            Some(id) => {
                let platform = self
                    .windows
                    .entry_mut(id)
                    .expect("active window scope must be registered")
                    .platform_mut();
                (platform, self.services.shared_mut())
            }
            None => self.services.parts_mut(),
        }
    }

    fn enter_window(
        &mut self,
        node: NodeId,
        spec: WindowSpec<'_>,
        frame_time: Instant,
    ) -> Option<FrameEnv> {
        if let Some(entry) = self.windows.entry_for_node_mut(node) {
            spec.config.apply_updates(entry.window());
            entry.window().request_redraw();
            entry.set_close_handler(spec.on_close_requested.clone());
            let id = entry.window().id();
            let env = entry.frame_env(frame_time);
            self.scope_stack.push(id);
            return Some(env);
        }

        match (self.open_window)(spec.config) {
            Ok(window) => {
                window.request_redraw();
                let id = self
                    .windows
                    .register(node, window, spec.on_close_requested.clone());
                let env = self
                    .windows
                    .entry_mut(id)
                    .expect("newly registered window")
                    .frame_env(frame_time);
                self.scope_stack.push(id);
                Some(env)
            }
            Err(error) => {
                self.first_error.get_or_insert(error);
                None
            }
        }
    }

    fn leave_window(&mut self) {
        let popped = self.scope_stack.pop();
        debug_assert!(popped.is_some());
    }

    fn remove_window(&mut self, node: NodeId) {
        self.windows.remove_node(node);
    }
}

struct ClearHost<'a> {
    windows: &'a mut WindowManager,
    services: &'a mut Services,
}

impl ReconcileHost for ClearHost<'_> {
    fn context_parts(&mut self) -> (&mut PlatformState, &mut SharedServices) {
        self.services.parts_mut()
    }

    fn enter_window(&mut self, _: NodeId, _: WindowSpec<'_>, _: Instant) -> Option<FrameEnv> {
        unreachable!("clear never enters window scopes")
    }

    fn leave_window(&mut self) {}

    fn remove_window(&mut self, node: NodeId) {
        self.windows.remove_node(node);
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
        can_poll_root: bool,
        open_window: &mut dyn FnMut(&WindowConfig) -> Result<OsWindow, WindowError>,
    ) -> Result<(), WindowError> {
        let mut host = WindowedReconcile {
            windows: &mut self.windows,
            services: &mut self.services,
            scope_stack: Vec::new(),
            open_window,
            first_error: None,
        };
        let env = FrameEnv::default().with_frame_time(frame_time);
        self.tree
            .reconcile_with(view, env, can_poll_root, &mut host);
        host.first_error.map_or(Ok(()), Err)
    }

    pub fn clear(&mut self) {
        let mut host = ClearHost {
            windows: &mut self.windows,
            services: &mut self.services,
        };
        self.tree.clear_with(&mut host);
    }

    pub fn window_ids(&self) -> Vec<WindowId> {
        self.windows.ids()
    }

    pub fn window(&self, id: WindowId) -> Option<&OsWindow> {
        self.windows.window(id)
    }

    pub fn live_windows_mut(
        &mut self,
    ) -> impl Iterator<Item = (&mut OsWindow, &mut PlatformState)> {
        self.windows.live_windows_mut()
    }

    pub fn sync_window_platform(&mut self, id: WindowId) {
        self.windows.sync_to_window(id);
    }

    /// Deliver a native window event. Unknown/deleted windows are ignored. Metric notifications
    /// request a redraw immediately and are coalesced until the next poll or direct window pass.
    pub fn window_event(&mut self, id: WindowId, event: &WindowEvent) -> Option<UpdateResult> {
        let entry = self.windows.entry_mut(id)?;
        let node_id = entry.node();
        let flags = match event {
            WindowEvent::CloseRequested => {
                entry.close_requested();
                return Some(UpdateResult::empty());
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                entry.note_env_change(EnvMask::DPI);
                UpdateResult::LAYOUT | UpdateResult::RENDER
            }
            WindowEvent::Resized { .. } => {
                entry.note_env_change(EnvMask::VIEWPORT_SIZE);
                UpdateResult::LAYOUT | UpdateResult::RENDER
            }
            WindowEvent::Theme(_) => {
                entry.window().request_redraw();
                self.tree
                    .invalidate_caches_from(node_id, UpdateResult::RENDER);
                return Some(UpdateResult::RENDER);
            }
            _ => return Some(UpdateResult::empty()),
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
            .invalidate_caches_from(node_id, UpdateResult::LAYOUT | UpdateResult::RENDER);
        true
    }

    /// Explicit environment invalidation, e.g. when a target/device change requires new drawing.
    /// Surface recreation alone does not imply CPU Draw definitions became invalid.
    /// Releases selected CPU cache values in this window, excluding nested windows.
    #[cfg(test)]
    pub fn invalidate_window_caches(&mut self, id: WindowId, flags: UpdateResult) -> bool {
        let Some(entry) = self.windows.entry_mut(id) else {
            return false;
        };
        let node_id = entry.node();
        entry.window().request_redraw();
        self.tree.invalidate_caches_from(node_id, flags);
        true
    }

    /// Poll one window's content before its measurement/layout/rendering passes.
    /// Nested native windows are polled separately.
    pub fn poll_window(&mut self, id: WindowId, frame_time: Instant) -> Option<PollSummary> {
        let entry = self.windows.entry_mut(id)?;
        let content = self.tree.window_content(entry.node());
        let (env, changed, platform) = entry.prepare_pass(frame_time);
        let mut summary = poll_subtree(
            &mut self.tree,
            content,
            env,
            changed,
            platform,
            self.services.shared_mut(),
        );
        if changed.contains(EnvMask::VIEWPORT_SIZE)
            && self.tree.is_subtree_resized(content, env.bounds())
        {
            summary.update |= UpdateResult::LAYOUT;
        }
        Some(summary)
    }

    /// Lay out one native window's content in its own viewport, independently of parent placement.
    pub fn layout_window(&mut self, id: WindowId, frame_time: Instant) -> bool {
        let Some((content, env, platform)) =
            prepare_window_pass(&mut self.windows, &mut self.tree, id, frame_time)
        else {
            return false;
        };
        layout_subtree(
            &mut self.tree,
            content,
            env.bounds(),
            env,
            platform,
            self.services.shared_mut(),
        );
        true
    }

    /// Build only this window's Scene. Nested native windows have separate passes.
    pub fn render_window(
        &mut self,
        id: WindowId,
        frame_time: Instant,
    ) -> Result<Option<Scene>, RenderError> {
        let Some((content, env, platform)) =
            prepare_window_pass(&mut self.windows, &mut self.tree, id, frame_time)
        else {
            return Ok(None);
        };
        if self.tree.is_subtree_resized(content, env.bounds()) {
            return Err(RenderError::LayoutRequired);
        }
        render_subtree(
            &mut self.tree,
            content,
            env,
            platform,
            self.services.shared_mut(),
        )
        .map(Some)
    }

    /// Dispatch input inside one native window; bubbling ends at its content root.
    pub fn input_window(
        &mut self,
        id: WindowId,
        event: &DeviceEvent,
        frame_time: Instant,
    ) -> InputResult {
        let Some((content, env, platform)) =
            prepare_window_pass(&mut self.windows, &mut self.tree, id, frame_time)
        else {
            return InputResult::default();
        };
        input_subtree(
            &mut self.tree,
            content,
            event,
            env,
            platform,
            self.services.shared_mut(),
        )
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
    pub fn windows_mut(&mut self) -> &mut WindowManager {
        &mut self.windows
    }

    #[cfg(test)]
    pub fn services(&self) -> &Services {
        &self.services
    }

    #[cfg(test)]
    pub fn services_mut(&mut self) -> &mut Services {
        &mut self.services
    }

    #[cfg(test)]
    pub fn tree_and_services_mut(&mut self) -> (&mut Tree, &mut Services) {
        (&mut self.tree, &mut self.services)
    }

    #[cfg(test)]
    pub fn measure_window_node(
        &mut self,
        id: WindowId,
        node: NodeId,
        constraints: crate::metrics::Constraints,
        frame_time: Instant,
    ) -> crate::metrics::Bounds {
        let entry = self.windows.entry_mut(id).expect("registered window");
        let env = entry.frame_env(frame_time);
        let platform = entry.platform_mut();
        crate::pass::layout::measure_subtree(
            &mut self.tree,
            node,
            constraints,
            env,
            platform,
            self.services.shared_mut(),
        )
    }
}

fn prepare_window_pass<'a>(
    windows: &'a mut WindowManager,
    tree: &mut Tree,
    id: WindowId,
    frame_time: Instant,
) -> Option<(NodeId, FrameEnv, &'a mut PlatformState)> {
    let entry = windows.entry_mut(id)?;
    let content = tree.window_content(entry.node());
    let (env, changed, platform) = entry.prepare_pass(frame_time);
    if !changed.is_empty() {
        tree.apply_env_changes_subtree(content, changed);
    }
    Some((content, env, platform))
}
