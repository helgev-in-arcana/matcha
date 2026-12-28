//! Coalesced redraw queue and node-scoped redraw handles.

use std::collections::HashSet;
use std::sync::Mutex;

use matcha_window::adapter::EventLoopProxy;
use matcha_window::application::Application;

use crate::arena::Id as NodeId;
use crate::shared::{Shared, Weak};

#[cfg(web)]
type Wake = dyn Fn();
#[cfg(not(web))]
type Wake = dyn Fn() + Send + Sync;

#[derive(Default)]
pub(super) struct Pending {
    pub nodes: HashSet<NodeId>,
    pub windows: bool,
}

/// Coalesces redraw requests across threads until the host takes a snapshot.
/// Never holds the lock while waking the host or evaluating widgets.
pub(crate) struct RedrawQueue {
    pending: Mutex<Option<Pending>>,
    wake: Option<Box<Wake>>,
}

impl RedrawQueue {
    pub(crate) fn detached() -> Shared<Self> {
        Shared::new(Self {
            pending: Mutex::default(),
            wake: None,
        })
    }

    pub(super) fn with_proxy<A: Application<Command = ()> + 'static>(
        proxy: Box<dyn EventLoopProxy<A>>,
    ) -> Shared<Self> {
        Shared::new(Self {
            pending: Mutex::default(),
            wake: Some(Box::new(move || proxy.send_command(()))),
        })
    }

    fn enqueue(&self, add: impl FnOnce(&mut Pending)) {
        let mut slot = self.pending.lock().expect("redraw queue poisoned");
        let should_wake = slot.is_none();
        add(slot.get_or_insert_default());
        drop(slot);
        if should_wake && let Some(wake) = &self.wake {
            wake();
        }
    }

    pub(super) fn windows(&self) {
        self.enqueue(|pending| pending.windows = true);
    }

    pub(super) fn take_pending(&self) -> Pending {
        self.pending
            .lock()
            .expect("redraw queue poisoned")
            .take()
            .unwrap_or_default()
    }

    pub(crate) fn take_requested(&self) -> bool {
        self.pending
            .lock()
            .expect("redraw queue poisoned")
            .take()
            .is_some()
    }
}

/// A weak, generation-checked redraw request. The UI resolves the current window at dispatch.
#[derive(Clone, Default)]
pub struct RedrawHandle {
    target: Option<(Weak<RedrawQueue>, NodeId)>,
}

impl RedrawHandle {
    pub(crate) fn for_node(queue: Option<Weak<RedrawQueue>>, node: NodeId) -> Self {
        Self {
            target: queue.map(|queue| (queue, node)),
        }
    }

    pub fn request(&self) {
        if let Some((request, node)) = &self.target
            && let Some(request) = request.upgrade()
        {
            let node = *node;
            request.enqueue(|pending| {
                pending.nodes.insert(node);
            });
        }
    }
}
