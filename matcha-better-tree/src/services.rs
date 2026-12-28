//! Resources shared across callbacks and per-host input and platform state.

mod platform;

pub(crate) use platform::PlatformState;

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use matcha_window::clipboard::Clipboard;

use crate::app::redraw::RedrawQueue;
use crate::app::runtime::Runtime;
use crate::pass::input::InputState;
use crate::shared::{Shared, Weak};

/// Clipboard and typed resources available to widgets through [Context](crate::context::Context).
#[derive(Default)]
pub struct SharedServices {
    redraw: Option<Weak<RedrawQueue>>,
    runtime: OnceLock<Shared<Runtime>>,
    clipboard: OnceLock<Clipboard>,
    resources: HashMap<TypeId, Arc<dyn Any + Send + Sync>>,
}

impl SharedServices {
    pub(crate) fn set_redraw_queue(&mut self, queue: Option<Weak<RedrawQueue>>) {
        self.redraw = queue;
    }

    pub(crate) fn redraw_queue(&self) -> Option<Weak<RedrawQueue>> {
        self.redraw.clone()
    }

    pub(crate) fn runtime(&self) -> &Shared<Runtime> {
        self.runtime.get_or_init(|| Shared::new(Runtime::new()))
    }

    pub fn clipboard(&self) -> &Clipboard {
        self.clipboard.get_or_init(Clipboard::new)
    }

    pub fn insert_resource<R: Any + Send + Sync>(&mut self, resource: R) -> Arc<R> {
        let arc = Arc::new(resource);
        self.resources.insert(
            TypeId::of::<R>(),
            Arc::clone(&arc) as Arc<dyn Any + Send + Sync>,
        );
        arc
    }

    pub fn resource<R: Any + Send + Sync>(&self) -> Option<Arc<R>> {
        self.resources
            .get(&TypeId::of::<R>())
            .and_then(|entry| Arc::clone(entry).downcast::<R>().ok())
    }

    pub fn get_or_init_resource<R: Any + Send + Sync>(
        &mut self,
        init: impl FnOnce() -> R,
    ) -> Arc<R> {
        let entry = self
            .resources
            .entry(TypeId::of::<R>())
            .or_insert_with(|| Arc::new(init()));
        Arc::clone(entry)
            .downcast::<R>()
            .expect("resource entry matches TypeId::of::<R>()")
    }
}

/// State tied to the standalone tree during reconciliation and UI passes.
#[derive(Default)]
pub(crate) struct Services {
    pub(crate) platform: PlatformState,
    pub(crate) shared: SharedServices,
    pub(crate) input: InputState,
}

impl Services {
    pub(crate) fn parts(&mut self) -> (&PlatformState, &mut SharedServices) {
        (&self.platform, &mut self.shared)
    }

    pub(crate) fn input_parts_mut(
        &mut self,
    ) -> (&mut PlatformState, &mut SharedServices, &mut InputState) {
        (&mut self.platform, &mut self.shared, &mut self.input)
    }
}
