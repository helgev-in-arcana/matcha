//! Host hooks and window-scope context supplied during tree reconciliation.

use web_time::Instant;

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::FrameEnv;
use crate::provide::{InheritedScope, ProvidedValue};
use crate::services::Services;
use crate::widget::Dirty;
use crate::window::config::WindowSpec;

/// Host hooks supplied during reconciliation to handle window scopes and services.
pub(crate) trait ReconcileHost {
    fn widget_context(&mut self, env: FrameEnv) -> Context<'_>;

    /// Enter a window declaration's scope, returning its child environment when live.
    /// When returning `None`, `leave_window` will not be called for this node.
    fn enter_window(
        &mut self,
        node: NodeId,
        spec: &WindowSpec,
        frame_time: Instant,
    ) -> Option<FrameEnv>;

    fn leave_window(&mut self);

    fn remove_window(&mut self, node: NodeId);

    /// Notify the host when an inherited context update invalidated caches inside a nested window.
    fn on_window_invalidated(&mut self, _node: NodeId, _dirty: Dirty) {}
}

pub(crate) struct ReconcileCtx<'a> {
    host: &'a mut dyn ReconcileHost,
    env: FrameEnv,
    can_poll: bool,
    inherited: InheritedScope,
}

impl<'a> ReconcileCtx<'a> {
    pub fn new(host: &'a mut dyn ReconcileHost, env: FrameEnv, can_poll: bool) -> Self {
        Self::with_inherited(host, env, can_poll, InheritedScope::empty())
    }

    fn with_inherited(
        host: &'a mut dyn ReconcileHost,
        env: FrameEnv,
        can_poll: bool,
        inherited: InheritedScope,
    ) -> Self {
        Self {
            host,
            env,
            can_poll,
            inherited,
        }
    }

    pub fn host(&mut self) -> &mut dyn ReconcileHost {
        self.host
    }

    pub fn node_context(&mut self, node: NodeId) -> Context<'_> {
        self.host
            .widget_context(self.env)
            .with_focus_node(node)
            .with_inherited(self.inherited.clone())
    }

    pub fn with_provided(&mut self, provided: ProvidedValue) -> ReconcileCtx<'_> {
        ReconcileCtx {
            host: self.host,
            env: self.env,
            can_poll: self.can_poll,
            inherited: self.inherited.push(provided),
        }
    }

    pub fn can_poll(&self) -> bool {
        self.can_poll
    }

    pub(super) fn enter_window(
        &mut self,
        node: NodeId,
        spec: &WindowSpec,
    ) -> Option<WindowScope<'_>> {
        let env = self.host.enter_window(node, spec, self.env.frame_time)?;
        Some(WindowScope {
            host: self.host,
            env,
            inherited: self.inherited.clone(),
        })
    }
}

pub(super) struct WindowScope<'a> {
    host: &'a mut dyn ReconcileHost,
    env: FrameEnv,
    inherited: InheritedScope,
}

impl WindowScope<'_> {
    pub fn context(&mut self) -> ReconcileCtx<'_> {
        ReconcileCtx::with_inherited(self.host, self.env, true, self.inherited.clone())
    }
}

impl Drop for WindowScope<'_> {
    fn drop(&mut self) {
        self.host.leave_window();
    }
}

impl ReconcileHost for Services {
    fn widget_context(&mut self, env: FrameEnv) -> Context<'_> {
        let (platform, shared, input) = self.input_parts_mut();
        let focused = input.focused_node();
        Context::new(env, Some(platform), shared)
            .with_focus_slot(input.pending_focus_mut())
            .with_focused_node(focused)
    }

    fn enter_window(&mut self, _: NodeId, _: &WindowSpec, _: Instant) -> Option<FrameEnv> {
        log::error!("Opening declared window: standalone Tree requires an App host");
        None
    }

    fn leave_window(&mut self) {}

    fn remove_window(&mut self, _: NodeId) {}
}
