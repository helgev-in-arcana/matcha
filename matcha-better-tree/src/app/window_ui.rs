//! Pairs the retained Tree with OS windows and persistent application services.

use std::any::TypeId;
use std::collections::HashSet;

use matcha_window::event::device_event::DeviceEvent;
use matcha_window::event::window_event::WindowEvent;
use matcha_window::window::{Window as OsWindow, WindowError, WindowId};
use plain_renderer::PlainRendererConfig;
#[cfg(test)]
use render_interface::Scene;
use web_time::Instant;

use super::RETRY_DELAY;
use super::redraw::RedrawQueue;
use super::runtime::Runtime;
use super::window_manager::{WindowEntry, WindowManager};
use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::{EnvMask, FrameEnv};
use crate::pass::WindowEnv;
use crate::pass::layout::layout_subtree;
use crate::pass::poll::{PollSummary, poll_subtree};
use crate::pass::render::{RenderError, RenderedFrame, render_subtree};
use crate::services::SharedServices;
use crate::shared::{Shared, Weak};
use crate::tree::Tree;
use crate::tree::reconcile::host::{ReconcileCtx, ReconcileHost};
use crate::widget::{AnyView, AppLifecycle, Dirty, NextPoll};
use crate::window::config::{WindowConfig, WindowSpec};

#[derive(Default)]
pub struct WindowedUi {
    default_renderer: PlainRendererConfig,
    tree: Tree,
    windows: WindowManager,
    shared: SharedServices,
    changes: WindowChanges,
}

#[derive(Default)]
struct WindowChanges {
    // One latest declaration per node. Its tree state decides when it can open.
    pending: Vec<PendingWindow>,
    redraw: HashSet<WindowId>,
}

struct PendingWindow {
    node: NodeId,
    spec: WindowSpec,
    // An unsuccessful open has no WindowId to schedule a frame on yet.
    retry_at: Option<Instant>,
}

impl PendingWindow {
    fn new(node: NodeId, spec: WindowSpec) -> Self {
        Self {
            node,
            spec,
            retry_at: None,
        }
    }

    fn ready(&self, now: Instant) -> bool {
        self.retry_at.is_none_or(|deadline| deadline <= now)
    }
}

impl WindowChanges {
    /// A newer declaration takes precedence over the last native settings.
    fn reopen(&mut self, node: NodeId, spec: WindowSpec) {
        if !self.pending.iter().any(|pending| pending.node == node) {
            self.pending.push(PendingWindow::new(node, spec));
        }
    }
}

struct WindowedReconcile<'a> {
    windows: &'a mut WindowManager,
    shared: &'a mut SharedServices,
    window: Option<WindowId>,
    changes: &'a mut WindowChanges,
}

impl ReconcileHost for WindowedReconcile<'_> {
    fn widget_context(&mut self, env: FrameEnv) -> Context<'_> {
        if let Some(id) = self.window {
            self.windows
                .entry_mut(id)
                .expect("active window scope must be registered")
                .widget_context(env, self.shared)
        } else {
            Context::new(env, None, self.shared)
        }
    }

    fn window_id(&self) -> Option<WindowId> {
        self.window
    }

    fn declare_window(&mut self, node: NodeId, spec: &WindowSpec) {
        // A render callback has no event loop. Open native windows on the next dispatch.
        let pending = &mut self.changes.pending;
        if let Some(previous) = pending.iter_mut().find(|p| p.node == node) {
            // Keep a failed open's deadline even if the parent redraws continuously.
            previous.spec = spec.clone();
        } else {
            pending.push(PendingWindow::new(node, spec.clone()));
        }
    }

    fn defer_window(&mut self, node: NodeId) {
        if let Some(spec) = self.windows.remove_node(node) {
            self.changes.reopen(node, spec);
        }
    }

    fn inherited_changed(&mut self, tree: &Tree, provider: NodeId, ty: TypeId) {
        // Input-only reads have no cache dependencies. Even an otherwise clean
        // window needs to present a frame to advance its input environment.
        for entry in self.windows.entries_mut() {
            if tree.inherits_from(entry.node(), provider, ty) {
                entry.note_inherited_change(ty);
                self.changes.redraw.insert(entry.window().id());
            }
        }
    }

    fn remove_window(&mut self, node: NodeId) {
        self.changes.pending.retain(|pending| pending.node != node);
        self.windows.remove_node(node);
    }
}

impl WindowedUi {
    #[cfg(test)]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_renderer_config(default_renderer: PlainRendererConfig) -> Self {
        Self {
            default_renderer,
            ..Self::default()
        }
    }

    pub fn set_redraw_queue(&mut self, queue: Option<Weak<RedrawQueue>>) {
        self.shared.set_redraw_queue(queue);
    }

    pub fn runtime(&self) -> Shared<Runtime> {
        Shared::clone(self.shared.runtime())
    }

    pub fn lifecycle(&mut self, event: AppLifecycle, now: Instant) {
        let (tree, mut host) = self.parts(None);
        tree.lifecycle(event, &mut host, |host, window| {
            if let Some(entry) = window.and_then(|id| host.windows.entry_mut(id)) {
                entry.widget_context(entry.frame_env(now), host.shared)
            } else {
                Context::new(FrameEnv::default().with_frame_time(now), None, host.shared)
            }
        });
    }

    fn parts(&mut self, window: Option<WindowId>) -> (&mut Tree, WindowedReconcile<'_>) {
        (
            &mut self.tree,
            WindowedReconcile {
                windows: &mut self.windows,
                shared: &mut self.shared,
                window,
                changes: &mut self.changes,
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
            &FrameEnv::default().with_frame_time(now).into(),
            EnvMask::empty(),
            false,
            &mut host,
        )
    }

    fn active_pending(&self) -> impl Iterator<Item = &PendingWindow> {
        self.changes.pending.iter().filter(|pending| {
            self.tree
                .node_ref(pending.node)
                .is_some_and(|node| node.state().active)
        })
    }

    pub fn has_pending_windows(&self, now: Instant) -> bool {
        !self.changes.redraw.is_empty() || self.active_pending().any(|p| p.ready(now))
    }

    pub fn window_retry(&self) -> NextPoll {
        self.active_pending()
            .filter_map(|p| p.retry_at)
            .min()
            .map_or(NextPoll::Wait, NextPoll::WaitUntil)
    }

    #[cfg(test)]
    pub fn flush_windows(
        &mut self,
        now: Instant,
        open: &mut dyn FnMut(&WindowConfig) -> Result<OsWindow, WindowError>,
    ) -> (HashSet<WindowId>, Option<WindowError>) {
        self.flush_windows_with_renderer(now, std::convert::identity, open)
    }

    pub fn flush_windows_with_renderer(
        &mut self,
        now: Instant,
        validate: impl Fn(PlainRendererConfig) -> PlainRendererConfig,
        open: &mut dyn FnMut(&WindowConfig) -> Result<OsWindow, WindowError>,
    ) -> (HashSet<WindowId>, Option<WindowError>) {
        let mut error = None;
        for mut pending in std::mem::take(&mut self.changes.pending) {
            let node = pending.node;
            let Some(declaration) = self.tree.node_ref(node) else {
                continue;
            };
            if !declaration.state().active || !pending.ready(now) {
                self.changes.pending.push(pending);
                continue;
            }
            let resolve = |requested: Option<PlainRendererConfig>| {
                requested.map_or(self.default_renderer, &validate)
            };
            let entry = if let Some(entry) = self.windows.entry_for_node_mut(node) {
                entry.update(pending.spec, resolve);
                entry
            } else {
                let window = match open(&pending.spec.config) {
                    Ok(window) => window,
                    Err(e) => {
                        error.get_or_insert(e);
                        pending.retry_at = Some(now + RETRY_DELAY);
                        self.changes.pending.push(pending);
                        continue;
                    }
                };
                let renderer = resolve(pending.spec.renderer);
                let entry = self.windows.register(node, window, pending.spec, renderer);
                self.tree
                    .bind_window_content(node, Some(entry.window().id()));
                entry
            };
            self.changes.redraw.insert(entry.window().id());
        }
        (self.take_redraws(), error)
    }

    /// Resolve each live handle once. Windowless nodes need a root poll.
    pub fn queue_redraws(&mut self, nodes: HashSet<NodeId>) -> bool {
        let mut root = false;
        for id in nodes {
            let Some(node) = self.tree.node_ref(id) else {
                continue;
            };
            if let Some(window) = node.window() {
                self.changes.redraw.insert(window);
            } else {
                root = true;
            }
        }
        root
    }

    pub fn request_redraws(&self, ids: impl IntoIterator<Item = WindowId>) {
        for id in ids {
            if let Some(window) = self.window(id) {
                window.request_redraw();
            }
        }
    }

    pub fn take_redraws(&mut self) -> HashSet<WindowId> {
        std::mem::take(&mut self.changes.redraw)
    }

    // A Window owns the deferred declaration. Run only its own callback here,
    // before picking the content root for the ordinary parent-first walk.
    fn apply_window(&mut self, id: WindowId, env: &WindowEnv) -> Option<NodeId> {
        let node = self.windows.entry(id)?.node();
        let (tree, mut host) = self.parts(Some(id));
        let mut rec =
            ReconcileCtx::with_inherited(&mut host, env.frame, true, env.inherited.clone());
        let state = tree.node_ref(node)?.state();
        let _ = tree.with_body_mut(node, |tree, body| body.poll(state, tree, node, &mut rec));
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
        while self.has_pending_windows(now) {
            let (ready, error) = self.flush_windows(now, open);
            for id in ready {
                if let Some(entry) = self.windows.entry(id) {
                    self.apply_window(id, &entry.snapshot(&self.tree, now));
                }
            }
            if let Some(e) = error {
                return Err(e);
            }
        }
        Ok(())
    }

    pub fn clear(&mut self) {
        self.changes = WindowChanges::default();
        self.tree.clear_with(|id| {
            self.windows.remove_node(id);
        });
    }

    pub fn drawable(&mut self, id: WindowId) -> Option<&mut OsWindow> {
        self.windows.entry_mut(id)?.drawable()
    }

    pub fn presentation_target(
        &mut self,
        id: WindowId,
    ) -> Option<(&OsWindow, &mut plain_renderer::RenderHistory)> {
        Some(self.windows.entry_mut(id)?.presentation_target())
    }

    pub fn destroy_surfaces(&mut self) {
        self.windows.destroy_surfaces();
    }

    pub fn has_frame(&self, id: WindowId) -> bool {
        self.windows.entry(id).is_some_and(WindowEntry::has_frame)
    }

    pub fn begin_frame(&mut self, id: WindowId, now: Instant) -> Option<WindowEnv> {
        let entry = self.windows.entry_mut(id)?;
        entry.clear_frame();
        Some(entry.snapshot(&self.tree, now))
    }

    pub fn end_frame(&mut self, id: WindowId, env: WindowEnv) {
        if let Some(entry) = self.windows.entry_mut(id) {
            entry.end_frame(env);
        }
    }

    #[cfg(test)]
    pub fn window_ids(&self) -> Vec<WindowId> {
        self.windows.ids()
    }

    pub fn window(&self, id: WindowId) -> Option<&OsWindow> {
        self.windows.window(id)
    }

    pub fn queue_unattached_windows(&mut self) {
        for entry in self.windows.entries_mut() {
            if !entry.window().has_surface() {
                self.changes.redraw.insert(entry.window().id());
            }
        }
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
                return Some(entry.run_input(
                    &mut self.tree,
                    &mut self.shared,
                    Instant::now(),
                    |pass| pass.window_focus(*focused),
                ));
            }
            _ => return Some(Dirty::empty()),
        };
        entry.window().request_redraw();
        Some(flags)
    }

    /// Reopen with the latest pending declaration or the destroyed window's settings.
    pub fn window_destroyed(&mut self, id: WindowId) -> bool {
        let Some((node_id, spec)) = self.windows.unregister(id) else {
            return false;
        };
        self.changes.reopen(node_id, spec);
        self.tree
            .invalidate_caches_from(node_id, Dirty::LAYOUT | Dirty::RENDER);
        true
    }

    /// Poll one window's content before its measurement/layout/rendering passes.
    /// Nested native windows are polled separately.
    pub fn poll_frame(&mut self, id: WindowId, env: &WindowEnv) -> Option<PollSummary> {
        let content = self.apply_window(id, env)?;
        let (changed, inherited_dirty) = self
            .windows
            .entry_mut(id)?
            .apply_env_changes(&mut self.tree, env.frame);
        let (tree, mut host) = self.parts(Some(id));
        let mut summary = poll_subtree(tree, content, env, changed, true, &mut host);
        summary.dirty |= inherited_dirty;
        if self.tree.is_subtree_resized(content, env.bounds()) {
            summary.dirty |= Dirty::LAYOUT;
        }
        Some(summary)
    }

    /// Lay out one native window's content in its own viewport, independently of parent placement.
    pub fn layout_frame(&mut self, id: WindowId, env: &WindowEnv) -> bool {
        let Some(entry) = self.windows.entry(id) else {
            return false;
        };
        let content = self.tree.window_content(entry.node());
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
    pub fn render_frame(
        &mut self,
        id: WindowId,
        env: &WindowEnv,
    ) -> Result<Option<RenderedFrame>, RenderError> {
        let Some(entry) = self.windows.entry(id) else {
            return Ok(None);
        };
        let content = self.tree.window_content(entry.node());
        if self.tree.is_subtree_resized(content, env.bounds()) {
            return Err(RenderError::LayoutRequired);
        }
        render_subtree(
            &mut self.tree,
            content,
            env,
            env.frame.viewport_size,
            entry.platform(),
            &mut self.shared,
        )
        .map(Some)
    }

    /// Dispatch input inside one native window; bubbling ends at its content root.
    pub fn input_window(
        &mut self,
        id: WindowId,
        event: &DeviceEvent,
        frame_time: Instant,
    ) -> Dirty {
        let Some(entry) = self.windows.entry_mut(id) else {
            return Dirty::empty();
        };
        entry.run_input(&mut self.tree, &mut self.shared, frame_time, |pass| {
            pass.dispatch(event).dirty
        })
    }

    /// Re-synchronize pointer hover, press and capture state, validate and flush focus, and
    /// resolve declarative cursor and IME state after layout or tree changes.
    pub fn sync_input_state_window(&mut self, id: WindowId, frame_time: Instant) -> Dirty {
        let Some(entry) = self.windows.entry_mut(id) else {
            return Dirty::empty();
        };
        entry.run_input(&mut self.tree, &mut self.shared, frame_time, |pass| {
            pass.sync()
        })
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

// Low-level tests may drive a single pass without beginning or presenting a frame.
#[cfg(test)]
impl WindowedUi {
    pub fn poll_window(&mut self, id: WindowId, now: Instant) -> Option<PollSummary> {
        let env = self.windows.entry(id)?.snapshot(&self.tree, now);
        self.poll_frame(id, &env)
    }

    fn prepare_content(&mut self, id: WindowId, now: Instant) -> Option<WindowEnv> {
        let entry = self.windows.entry_mut(id)?;
        let content = self.tree.window_content(entry.node());
        let env = entry.snapshot(&self.tree, now);
        let (changed, _) = entry.apply_env_changes(&mut self.tree, env.frame);
        self.tree.apply_env_changes_subtree(content, changed);
        Some(env)
    }

    pub fn layout_window(&mut self, id: WindowId, now: Instant) -> bool {
        self.prepare_content(id, now)
            .is_some_and(|env| self.layout_frame(id, &env))
    }

    pub fn render_window(
        &mut self,
        id: WindowId,
        now: Instant,
    ) -> Result<Option<Scene>, RenderError> {
        let Some(env) = self.prepare_content(id, now) else {
            return Ok(None);
        };
        self.render_frame(id, &env).map(|f| f.map(|f| f.scene))
    }
}
