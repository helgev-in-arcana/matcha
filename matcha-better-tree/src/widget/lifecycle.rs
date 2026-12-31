//! Widget invalidation, polling schedule, and widget state.

use web_time::Instant;

bitflags::bitflags! {
    /// Independent invalidation requests for this widget. Empty means no change.
    /// Child structure and descendant layout changes are detected separately by the framework.
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    #[must_use]
    pub struct Dirty: u8 {
        /// Invalidate measurement and child layout on this widget and its ancestors.
        /// Does not invalidate drawing when the widget's own Bounds stay unchanged.
        const LAYOUT = 1 << 0;
        /// Invalidate this widget's local drawing without invalidating measurement/layout.
        const RENDER = 1 << 1;
        /// Refresh paint/hit envelopes and their ancestors without remeasuring.
        /// Also report RENDER if the cached drawing definitions changed.
        const BOUNDS = 1 << 2;
    }
}

/// When a widget next wants to be polled.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum NextPoll {
    #[default]
    Wait,
    Poll,
    WaitUntil(Instant),
}

impl NextPoll {
    /// Combine independent wake requests. `Poll` takes precedence over waiting,
    /// `Wait` leaves the other request unchanged, and deadlines use the earlier time.
    #[must_use]
    pub fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Poll, _) | (_, Self::Poll) => Self::Poll,
            (Self::Wait, next) | (next, Self::Wait) => next,
            (Self::WaitUntil(a), Self::WaitUntil(b)) => Self::WaitUntil(a.min(b)),
        }
    }

    pub fn is_due(self, now: Instant) -> bool {
        match self {
            Self::Wait => false,
            Self::Poll => true,
            Self::WaitUntil(deadline) => deadline <= now,
        }
    }
}

/// Local state observed during polling, measurement and layout.
/// Ancestors can hide an active subtree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WidgetState {
    /// Whether the parent still declares this widget. False during exit.
    pub declared: bool,
    /// Participation in layout and drawing. Initially false in a standalone tree
    /// or window content. Only declared, active widgets accept input.
    pub active: bool,
}

impl WidgetState {
    /// Show a declared widget or finish its exit, without scheduling work.
    pub fn default_effect(self) -> PollEffect {
        self.effect(Dirty::empty(), NextPoll::Wait)
    }

    /// Report work with the default participation policy.
    pub fn effect(self, dirty: Dirty, next_poll: NextPoll) -> PollEffect {
        PollEffect {
            active: self.declared,
            dirty,
            next_poll,
        }
    }
}

/// Application lifecycle transition delivered to [`super::WidgetInput::notify`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AppLifecycle {
    /// The application resumed (before the host creates or reattaches surfaces).
    Resumed,
    /// The application was suspended.
    Suspended,
    /// The application is exiting, delivered before the widget tree is cleared.
    Exiting,
}

/// Result of one widget's poll. An undeclared, inactive widget is removed
/// along with its subtree, discarding its work and wake requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub struct PollEffect {
    /// Participate in layout and drawing. The tree handles changes in participation.
    pub active: bool,
    /// Invalidate local caches even while hidden.
    pub dirty: Dirty,
    /// Schedule the next poll even while hidden.
    pub next_poll: NextPoll,
}

impl PollEffect {
    /// Restrict participation without prolonging a default exit.
    pub fn active_if(mut self, condition: bool) -> Self {
        self.active &= condition;
        self
    }
}

#[test]
fn default_participation_follows_declaration_and_can_be_restricted() {
    let dirty = Dirty::LAYOUT | Dirty::RENDER;
    let next_poll = NextPoll::WaitUntil(Instant::now());
    for declared in [false, true] {
        for active in [false, true] {
            let effect = WidgetState { declared, active }.effect(dirty, next_poll);
            assert_eq!(
                effect.active_if(true),
                PollEffect {
                    active: declared,
                    dirty,
                    next_poll
                }
            );
            assert_eq!(
                effect.active_if(false),
                PollEffect {
                    active: false,
                    dirty,
                    next_poll
                }
            );
        }
    }
}
