//! Pending widget polls for active windows.

use std::collections::HashMap;

use matcha_window::adapter::ControlFlow;
use matcha_window::window::WindowId;
use web_time::Instant;

use crate::widget::lifecycle::NextPoll;

#[derive(Default)]
pub(super) struct PollSchedule {
    // Each full window traversal replaces its request. No widget identities are retained here.
    requests: HashMap<WindowId, NextPoll>,
    root: NextPoll,
}

impl PollSchedule {
    pub fn record(&mut self, id: WindowId, next: NextPoll) {
        if next == NextPoll::Wait {
            self.requests.remove(&id);
        } else {
            self.requests.insert(id, next);
        }
    }

    pub fn record_root(&mut self, next: NextPoll) {
        self.root = next;
    }

    pub fn is_root_due(&self, now: Instant) -> bool {
        self.root.is_due(now)
    }

    pub fn remove(&mut self, id: WindowId) {
        self.requests.remove(&id);
    }

    pub fn retain_live(&mut self, mut is_live: impl FnMut(WindowId) -> bool) {
        self.requests.retain(|&id, _| is_live(id));
    }

    /// A due request is consumed once. The next frame supplies a new deadline.
    pub fn take_ready_windows(&mut self, now: Instant) -> impl Iterator<Item = WindowId> + '_ {
        self.requests
            .extract_if(move |_, next| next.is_due(now))
            .map(|(id, _)| id)
    }

    pub fn control_flow(&self) -> ControlFlow {
        self.requests
            .values()
            .copied()
            .fold(self.root, NextPoll::merge)
            .into()
    }
}

impl From<NextPoll> for ControlFlow {
    fn from(next: NextPoll) -> Self {
        match next {
            NextPoll::Wait => Self::Wait,
            NextPoll::Poll => Self::Poll,
            NextPoll::WaitUntil(deadline) => Self::WaitUntil(deadline),
        }
    }
}
