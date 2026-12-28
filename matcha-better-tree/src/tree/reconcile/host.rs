//! Host hooks and window-scope context supplied during tree reconciliation.

use std::any::TypeId;

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::FrameEnv;
use crate::provide::{InheritedScope, ProvidedValue};
use crate::services::Services;
use crate::tree::Tree;
use crate::window::config::WindowSpec;

/// Host hooks supplied during reconciliation to handle window scopes and services.
pub(crate) trait ReconcileHost {
    fn widget_context(&mut self, env: FrameEnv) -> Context<'_>;
    fn window_id(&self) -> Option<matcha_window::window::WindowId> {
        None
    }

    fn declare_window(&mut self, node: NodeId, spec: &WindowSpec);

    fn defer_window(&mut self, _node: NodeId) {}
    fn inherited_changed(&mut self, _tree: &Tree, _provider: NodeId, _ty: TypeId) {}

    fn remove_window(&mut self, node: NodeId);
}

pub(crate) struct ReconcileCtx<'a> {
    host: &'a mut dyn ReconcileHost,
    env: FrameEnv,
    allow_transitions: bool,
    inherited: InheritedScope,
}

impl<'a> ReconcileCtx<'a> {
    pub fn new(host: &'a mut dyn ReconcileHost, env: FrameEnv, allow_transitions: bool) -> Self {
        Self::with_inherited(host, env, allow_transitions, InheritedScope::empty())
    }

    pub(crate) fn with_inherited(
        host: &'a mut dyn ReconcileHost,
        env: FrameEnv,
        allow_transitions: bool,
        inherited: InheritedScope,
    ) -> Self {
        Self {
            host,
            env,
            allow_transitions,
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

    pub(crate) fn reborrow(&mut self) -> ReconcileCtx<'_> {
        ReconcileCtx::with_inherited(
            self.host,
            self.env,
            self.allow_transitions,
            self.inherited.clone(),
        )
    }

    pub(crate) fn provide(&mut self, value: ProvidedValue) {
        self.inherited = self.inherited.push(value);
    }

    pub fn allow_transitions(&self) -> bool {
        self.allow_transitions
    }
}

impl ReconcileHost for Services {
    fn widget_context(&mut self, env: FrameEnv) -> Context<'_> {
        let (platform, shared, input) = self.input_parts_mut();
        input.widget_context(Context::new(env, Some(platform), shared))
    }

    fn declare_window(&mut self, _: NodeId, _: &WindowSpec) {
        log::error!("Opening declared windows requires an App host");
    }
    fn remove_window(&mut self, _: NodeId) {}
}
