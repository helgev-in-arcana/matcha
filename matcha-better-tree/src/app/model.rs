//! Root model trait, runtime context, and coalesced view-update wakeup handle.

use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};

use matcha_window::adapter::EventLoopProxy;
use matcha_window::application::Application;

use super::runtime::Runtime;
use crate::ui_tree::widget::View;

#[cfg(web)]
pub(super) use std::rc::{Rc as Shared, Weak};
#[cfg(not(web))]
pub(super) use std::sync::{Arc as Shared, Weak};

/// Produces a view on the UI thread. A parent can drive a child model by calling
/// its `view` with the same context wherever the child's output is needed.
/// The app delivers lifecycle callbacks synchronously to its root model.
pub trait Model {
    /// Called when the event loop initializes, with a live view update handle.
    /// Each [`Component`](crate::component::Component) has its own initialization
    /// callback on its pod's first view evaluation.
    fn init(&mut self, _ctx: &ModelContext<'_>) {}

    /// Called when the application resumes, before the host creates surfaces.
    fn resumed(&mut self, _ctx: &ModelContext<'_>) {}

    /// Called when the application is suspended.
    fn suspended(&mut self, _ctx: &ModelContext<'_>) {}

    /// Called before the app clears its widget tree. View update requests have
    /// already been disabled, and the app does not wait for spawned tasks.
    fn exiting(&mut self, _ctx: &ModelContext<'_>) {}

    /// Apply any pending model input and return the current UI declaration.
    fn view(&mut self, ctx: &ModelContext<'_>) -> impl View;
}

/// App services available during model callbacks.
///
/// On native targets the app enters its Tokio runtime for lifecycle callbacks
/// and [`Model::view`], including synchronous calls to children. It restores
/// the caller's runtime context when each callback returns.
pub struct ModelContext<'a> {
    runtime: &'a Runtime,
    view_update_handle: ViewUpdateHandle,
}

impl<'a> ModelContext<'a> {
    pub(super) fn new(runtime: &'a Runtime, request: Option<&Shared<ViewRequest>>) -> Self {
        Self {
            runtime,
            view_update_handle: ViewUpdateHandle {
                request: request.map(Shared::downgrade),
            },
        }
    }

    /// Spawn a detached task on the app's Tokio runtime (native) or the browser's
    /// microtask queue (Web). Native futures must be `Send`. Dropping the app
    /// shuts down its native runtime. Browser tasks may outlive the app.
    pub fn spawn(&self, future: impl Future<Output = ()> + utils::MaybeSend + 'static) {
        self.runtime.spawn(future);
    }

    /// Borrow the handle for requesting a root view evaluation.
    /// Clone it to keep it in a widget callback or task.
    pub fn view_update_handle(&self) -> &ViewUpdateHandle {
        &self.view_update_handle
    }
}

pub(super) trait ViewWake: utils::MaybeSendSync {
    fn wake(&self);
}

impl<A: Application<Command = ()> + 'static> ViewWake for Box<dyn EventLoopProxy<A>> {
    fn wake(&self) {
        self.send_command(());
    }
}

pub(super) struct ViewRequest<W: ?Sized = dyn ViewWake> {
    pending: AtomicBool,
    wake: W,
}

impl ViewRequest {
    pub fn new<A: Application<Command = ()> + 'static>(
        proxy: Box<dyn EventLoopProxy<A>>,
    ) -> Shared<Self> {
        let request: Shared<ViewRequest<Box<dyn EventLoopProxy<A>>>> = Shared::new(ViewRequest {
            pending: AtomicBool::new(false),
            wake: proxy,
        });
        request
    }
}

impl<W: ViewWake + ?Sized> ViewRequest<W> {
    pub fn request(&self) {
        if !self.pending.swap(true, Ordering::AcqRel) {
            self.wake.wake();
        }
    }

    pub fn take_pending(&self) -> bool {
        self.pending.swap(false, Ordering::AcqRel)
    }
}

/// A handle for scheduling a root view evaluation with [`request`](Self::request).
#[derive(Clone)]
pub struct ViewUpdateHandle {
    request: Option<Weak<ViewRequest>>,
}

impl ViewUpdateHandle {
    /// Coalesces requests until the host consumes them. The weak handle allows
    /// a task holding it to outlive the app.
    pub fn request(&self) {
        if let Some(request) = self.request.as_ref().and_then(Weak::upgrade) {
            request.request();
        }
    }
}
