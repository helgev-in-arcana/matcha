//! Pairs the retained Tree with OS windows and persistent application services.

use matcha_window::event::device_event::DeviceEvent;
use matcha_window::event::window_event::WindowEvent;
use matcha_window::window::{Window as OsWindow, WindowError, WindowId};
use render_interface::Scene;
use web_time::Instant;

use super::redraw::RedrawQueue;
use super::runtime::Runtime;
use super::window_manager::{WindowEntry, WindowManager};
use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::dpi::scale_device_event_to_logical;
use crate::env::{EnvMask, FrameEnv};
use crate::pass::input::{input_subtree, sync_input_state_subtree, window_focus_changed_subtree};
use crate::pass::layout::layout_subtree;
use crate::pass::poll::{PollSummary, poll_subtree};
use crate::pass::render::{RenderError, render_subtree};
use crate::provide::InheritedScope;
use crate::services::SharedServices;
use crate::shared::{Shared, Weak};
use crate::tree::Tree;
use crate::tree::reconcile::host::{ReconcileCtx, ReconcileHost};
use crate::widget::{AnyView, AppLifecycle, Dirty, InputEffect};
use crate::window::config::{WindowConfig, WindowSpec};

#[derive(Default)]
pub struct WindowedUi {
    tree: Tree,
    windows: WindowManager,
    shared: SharedServices,
    pending: Vec<(NodeId, WindowSpec)>,
}

struct WindowedReconcile<'a> {
    windows: &'a mut WindowManager,
    shared: &'a mut SharedServices,
    window: Option<WindowId>,
    pending: &'a mut Vec<(NodeId, WindowSpec)>,
}

impl ReconcileHost for WindowedReconcile<'_> {
    fn widget_context(&mut self, env: FrameEnv) -> Context<'_> {
        if let Some(id) = self.window {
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

    fn window_id(&self) -> Option<WindowId> {
        self.window
    }

    fn declare_window(&mut self, node: NodeId, spec: &WindowSpec) {
        // A render callback has no event loop. Open native windows on the next dispatch.
        if let Some((_, previous)) = self.pending.iter_mut().find(|(id, _)| *id == node) {
            *previous = spec.clone();
        } else {
            self.pending.push((node, spec.clone()));
        }
    }

    fn remove_window(&mut self, node: NodeId) {
        self.pending.retain(|(id, _)| *id != node);
        self.windows.remove_node(node);
    }
}

impl WindowedUi {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_redraw_queue(&mut self, queue: Option<Weak<RedrawQueue>>) {
        self.shared.set_redraw_queue(queue);
    }

    pub fn runtime(&self) -> Shared<Runtime> {
        Shared::clone(self.shared.runtime())
    }

    pub fn lifecycle(&mut self, event: AppLifecycle, now: Instant) {
        let windows = &self.windows;
        let shared = &mut self.shared;
        self.tree
            .visit_all_widgets_mut(|widget, id, window, inherited| {
                let (env, platform) = window
                    .and_then(|wid| windows.entry(wid))
                    .map_or_else(
                        || (FrameEnv::default().with_frame_time(now), None),
                        |entry| (entry.frame_env(now), Some(entry.platform())),
                    );
                let mut ctx = Context::new(env, platform, shared)
                    .with_focus_node(id)
                    .with_inherited(inherited.clone());
                widget.lifecycle(event, &mut ctx);
            });
    }

    fn parts(&mut self, window: Option<WindowId>) -> (&mut Tree, WindowedReconcile<'_>) {
        (
            &mut self.tree,
            WindowedReconcile {
                windows: &mut self.windows,
                shared: &mut self.shared,
                window,
                pending: &mut self.pending,
            },
        )
    }

    pub fn declare(&mut self, view: &dyn AnyView, now: Instant) {
        let (tree, mut host) = self.parts(None);
        tree.reconcile_with(
            view,
            FrameEnv::default().with_frame_time(now),
            false,
            &mut host,
        );
    }

    pub fn poll_root(&mut self, now: Instant) -> PollSummary {
        let (tree, mut host) = self.parts(None);
        let Some(root) = tree.root() else {
            return PollSummary::default();
        };
        poll_subtree(
            tree,
            root,
            FrameEnv::default().with_frame_time(now),
            EnvMask::empty(),
            false,
            &mut host,
        )
    }

    pub fn has_pending_windows(&self) -> bool {
        !self.pending.is_empty()
    }

    pub fn flush_windows(
        &mut self,
        open: &mut dyn FnMut(&WindowConfig) -> Result<OsWindow, WindowError>,
    ) -> (Vec<WindowId>, Option<WindowError>) {
        let mut ready = Vec::new();
        let mut error = None;
        for (node, spec) in std::mem::take(&mut self.pending) {
            if self.tree.node_ref(node).is_none() {
                continue;
            }
            if let Some(entry) = self.windows.entry_for_node_mut(node) {
                entry.update(spec);
                ready.push(entry.window().id());
            } else {
                match open(&spec.config) {
                    Ok(window) => {
                        let id = window.id();
                        self.windows.register(node, window, spec);
                        self.tree.bind_window_content(node, Some(id));
                        ready.push(id);
                    }
                    Err(e) => {
                        error.get_or_insert(e);
                        self.pending.push((node, spec));
                    }
                }
            }
        }
        (ready, error)
    }

    pub fn owner(&self, node: NodeId) -> Option<Option<WindowId>> {
        self.tree.node_ref(node).map(|node| node.window())
    }

    // A Window owns the deferred declaration. Run only its own callback here,
    // before picking the content root for the ordinary parent-first walk.
    fn apply_window(&mut self, id: WindowId, now: Instant) -> Option<NodeId> {
        let entry = self.windows.entry(id)?;
        let node = entry.node();
        let env = entry.frame_env(now);
        let (tree, mut host) = self.parts(Some(id));
        let inherited = InheritedScope::resolve_ancestors(tree, node);
        let mut rec = ReconcileCtx::with_inherited(&mut host, env, true, inherited);
        let phase = tree.node_ref(node)?.phase();
        let _ = tree.with_body_mut(node, |tree, body| body.poll(phase, tree, node, &mut rec));
        Some(tree.window_content(node))
    }

    /// Drive all pending declarations synchronously for low-level tree tests.
    #[cfg(test)]
    pub fn try_update(
        &mut self,
        view: &dyn AnyView,
        now: Instant,
        open: &mut dyn FnMut(&WindowConfig) -> Result<OsWindow, WindowError>,
    ) -> Result<(), WindowError> {
        self.declare(view, now);
        while self.has_pending_windows() {
            let (ready, error) = self.flush_windows(open);
            for id in ready {
                self.apply_window(id, now);
            }
            if let Some(e) = error {
                return Err(e);
            }
        }
        Ok(())
    }

    pub fn clear(&mut self) {
        self.pending.clear();
        self.tree.clear_with(|id| self.windows.remove_node(id));
    }

    pub fn drawable(&self, id: WindowId) -> Option<&OsWindow> {
        let entry = self.windows.entry(id)?;
        entry.is_drawable().then(|| entry.window())
    }

    pub fn has_frame(&self, id: WindowId) -> bool {
        self.windows.entry(id).is_some_and(WindowEntry::has_frame)
    }

    pub fn begin_frame(&mut self, id: WindowId) {
        if let Some(entry) = self.windows.entry_mut(id) {
            entry.begin_frame();
        }
    }

    pub fn end_frame(&mut self, id: WindowId) {
        if let Some(entry) = self.windows.entry_mut(id) {
            entry.end_frame();
        }
    }

    #[cfg(test)]
    pub fn window_ids(&self) -> Vec<WindowId> {
        self.windows.ids()
    }

    pub fn window(&self, id: WindowId) -> Option<&OsWindow> {
        self.windows.window(id)
    }

    pub fn for_each_window_mut(&mut self, f: impl FnMut(&mut OsWindow)) {
        self.windows.for_each_window_mut(f);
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
            WindowEvent::Occluded(hidden) => {
                entry.set_occluded(*hidden);
                return Some(Dirty::empty());
            }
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
                let Some(content) = self
                    .tree
                    .node_ref(node_id)?
                    .body()
                    .branch()
                    .child_ids()
                    .next()
                else {
                    entry
                        .platform_and_input_mut()
                        .1
                        .set_empty_window_focus(*focused);
                    return Some(Dirty::empty());
                };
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
        let Some((node_id, spec)) = self.windows.unregister(id) else {
            return false;
        };
        if !self.pending.iter().any(|(n, _)| *n == node_id) {
            self.pending.push((node_id, spec));
        }
        self.tree
            .invalidate_caches_from(node_id, Dirty::LAYOUT | Dirty::RENDER);
        true
    }

    /// Poll one window's content before its measurement/layout/rendering passes.
    /// Nested native windows are polled separately.
    pub fn poll_window(&mut self, id: WindowId, frame_time: Instant) -> Option<PollSummary> {
        let content = self.apply_window(id, frame_time)?;
        let (env, changed) = self.windows.entry_mut(id)?.begin_pass(frame_time);
        let (tree, mut host) = self.parts(Some(id));
        let mut summary = poll_subtree(tree, content, env, changed, true, &mut host);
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
        let scale_factor = entry.input_scale_factor();
        let logical_event = scale_device_event_to_logical(event, scale_factor);
        let Some(content) = self
            .tree
            .node_ref(entry.node())
            .and_then(|n| n.body().branch().child_ids().next())
        else {
            return InputEffect::default();
        };
        let env = entry.frame_env(frame_time);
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

    /// Input routing already drained focus. Never repeat the post-frame hover pass.
    pub fn finish_window_update(&mut self, id: WindowId, update: Dirty) {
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
        let mut ctx =
            Context::new(env, Some(entry.platform()), &mut self.shared).with_inherited(inherited);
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
