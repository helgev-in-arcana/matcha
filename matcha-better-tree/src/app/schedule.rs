//! Active surface gating and per-window widget poll scheduling.

use std::collections::HashMap;

use matcha_window::adapter::ControlFlow;
use matcha_window::window::WindowId;
use web_time::Instant;

use crate::widget::lifecycle::NextPoll;

#[derive(Default)]
pub(super) struct PollSchedule {
    // Each full window traversal replaces its request. No widget identities are retained here.
    requests: HashMap<WindowId, NextPoll>,
}

impl PollSchedule {
    pub fn record(&mut self, id: WindowId, next: NextPoll) {
        if next == NextPoll::Wait {
            self.requests.remove(&id);
        } else {
            self.requests.insert(id, next);
        }
    }

    pub fn remove(&mut self, id: WindowId) {
        self.requests.remove(&id);
    }

    pub fn retain_live(&mut self, mut is_live: impl FnMut(WindowId) -> bool) {
        self.requests.retain(|&id, _| is_live(id));
    }

    pub fn ready_windows(&self, now: Instant) -> Vec<WindowId> {
        self.requests
            .iter()
            .filter_map(|(&id, &next)| next.is_due(now).then_some(id))
            .collect()
    }

    pub fn control_flow(&self) -> ControlFlow {
        self.requests
            .values()
            .copied()
            .fold(NextPoll::Wait, NextPoll::merge)
            .into()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.requests.is_empty()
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

pub(super) enum SurfaceState {
    Suspended,
    Active(PollSchedule),
}

impl SurfaceState {
    pub fn is_active(&self) -> bool {
        matches!(self, Self::Active(_))
    }

    /// Transitions to Active if Suspended. Returns true if resuming from suspension.
    pub fn activate(&mut self) -> bool {
        if self.is_active() {
            false
        } else {
            *self = Self::Active(PollSchedule::default());
            true
        }
    }

    pub fn suspend(&mut self) {
        *self = Self::Suspended;
    }

    pub fn schedule_mut(&mut self) -> Option<&mut PollSchedule> {
        match self {
            Self::Suspended => None,
            Self::Active(schedule) => Some(schedule),
        }
    }

    pub fn control_flow(&self) -> ControlFlow {
        match self {
            Self::Suspended => ControlFlow::Wait,
            Self::Active(schedule) => schedule.control_flow(),
        }
    }

    #[cfg(test)]
    pub fn is_schedule_empty(&self) -> bool {
        match self {
            Self::Suspended => true,
            Self::Active(schedule) => schedule.is_empty(),
        }
    }
}
