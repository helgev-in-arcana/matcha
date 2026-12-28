//! Widget invalidation, polling schedule, and lifecycle phase value types.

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

/// This widget's participation in its parent's layout. An inactive ancestor can still
/// hide an active descendant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WidgetPhase {
    /// Mounted and polled, but not yet included in layout, drawing, or hit testing.
    PendingEnter,
    /// Declared and participating in the tree.
    Active,
    /// No longer declared. Still included in layout and drawing, but not in hit testing.
    Exiting,
}

impl WidgetPhase {
    /// Whether this widget participates in parent layout and rendering.
    pub fn is_participating(self) -> bool {
        !matches!(self, Self::PendingEnter)
    }

    /// Whether this widget accepts pointer hit-testing.
    pub fn accepts_input(self) -> bool {
        matches!(self, Self::Active)
    }

    /// Enter or finish exiting on this poll; while active, request no work.
    pub fn default_effect(self) -> PollEffect {
        self.effect(Dirty::empty(), NextPoll::Wait)
    }

    /// Report work while following the default entry and exit behavior.
    /// Exiting widgets finish immediately, discarding both requests. Return
    /// [`PollEffect::Keep`] explicitly to continue an exit animation.
    pub fn effect(self, dirty: Dirty, next_poll: NextPoll) -> PollEffect {
        match self {
            Self::PendingEnter => PollEffect::Enter { dirty, next_poll },
            Self::Active => PollEffect::Keep { dirty, next_poll },
            Self::Exiting => PollEffect::FinishExit,
        }
    }
}

/// Application lifecycle transition delivered to [`super::Widget::lifecycle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AppLifecycle {
    /// The application resumed (before the host creates or reattaches surfaces).
    Resumed,
    /// The application was suspended.
    Suspended,
    /// The application is exiting, delivered before the widget tree is cleared.
    Exiting,
}

/// This widget's requested action. Only the cache and timing requests are aggregated;
/// entry and exit apply to this node alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub enum PollEffect {
    /// Keep the current phase. In particular, `NextPoll::Wait` does not remove a widget.
    Keep { dirty: Dirty, next_poll: NextPoll },
    /// Join the active children. The tree handles relayout. In any other phase
    /// this behaves like `Keep` with the same work.
    Enter { dirty: Dirty, next_poll: NextPoll },
    /// Release this subtree, including its wake requests. In any phase other than
    /// `Exiting`, this has no effect.
    FinishExit,
}

impl Default for PollEffect {
    fn default() -> Self {
        Self::Keep {
            dirty: Dirty::empty(),
            next_poll: NextPoll::Wait,
        }
    }
}

#[test]
fn phase_effect_preserves_work_until_exit() {
    let dirty = Dirty::LAYOUT | Dirty::RENDER;
    let next_poll = NextPoll::WaitUntil(Instant::now());
    assert_eq!(
        WidgetPhase::PendingEnter.effect(dirty, next_poll),
        PollEffect::Enter { dirty, next_poll }
    );
    assert_eq!(
        WidgetPhase::Active.effect(dirty, next_poll),
        PollEffect::Keep { dirty, next_poll }
    );
    assert_eq!(
        WidgetPhase::Exiting.effect(dirty, next_poll),
        PollEffect::FinishExit
    );
}
