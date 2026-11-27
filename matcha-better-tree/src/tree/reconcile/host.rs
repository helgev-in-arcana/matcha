//! Host hooks and window-scope context supplied during tree reconciliation.

use web_time::Instant;

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::FrameEnv;
use crate::services::Services;
use crate::window::config::WindowSpec;

/// Host hooks supplied during reconciliation to handle window scopes and services.
pub trait ReconcileHost {
    fn widget_context(&mut self, env: FrameEnv) -> Context<'_>;

    /// Enter a window declaration's scope, returning its child environment when live.
    /// When returning `None`, `leave_window` will not be called for this node.
    fn enter_window(
        &mut self,
        node: NodeId,
        spec: WindowSpec<'_>,
        frame_time: Instant,
    ) -> Option<FrameEnv>;

    fn leave_window(&mut self);

    fn remove_window(&mut self, node: NodeId);
}

pub struct ReconcileCtx<'a> {
    host: &'a mut dyn ReconcileHost,
    env: FrameEnv,
    can_poll: bool,
}

impl<'a> ReconcileCtx<'a> {
    pub fn new(host: &'a mut dyn ReconcileHost, env: FrameEnv, can_poll: bool) -> Self {
        Self {
            host,
            env,
            can_poll,
        }
    }

    pub fn host(&mut self) -> &mut dyn ReconcileHost {
        self.host
    }

    pub fn node_context(&mut self, node: NodeId) -> Context<'_> {
        self.host.widget_context(self.env).with_focus_node(node)
    }

    pub fn can_poll(&self) -> bool {
        self.can_poll
    }

    pub(super) fn enter_window(
        &mut self,
        node: NodeId,
        spec: WindowSpec<'_>,
    ) -> Option<WindowScope<'_>> {
        let env = self.host.enter_window(node, spec, self.env.frame_time)?;
        Some(WindowScope {
            host: self.host,
            env,
        })
    }
}

pub(super) struct WindowScope<'a> {
    host: &'a mut dyn ReconcileHost,
    env: FrameEnv,
}

impl WindowScope<'_> {
    pub fn context(&mut self) -> ReconcileCtx<'_> {
        ReconcileCtx::new(self.host, self.env, true)
    }
}

impl Drop for WindowScope<'_> {
    fn drop(&mut self) {
        self.host.leave_window();
    }
}

pub(super) struct StandaloneHost<'a> {
    pub services: &'a mut Services,
}

impl ReconcileHost for StandaloneHost<'_> {
    fn widget_context(&mut self, env: FrameEnv) -> Context<'_> {
        let (platform, shared, input) = self.services.input_parts_mut();
        Context::new(env, Some(platform), shared).with_focus_slot(input.pending_focus_mut())
    }

    fn enter_window(&mut self, _: NodeId, _: WindowSpec<'_>, _: Instant) -> Option<FrameEnv> {
        log::error!("Opening declared window: standalone Tree requires an App host");
        None
    }

    fn leave_window(&mut self) {}

    fn remove_window(&mut self, _: NodeId) {}
}
