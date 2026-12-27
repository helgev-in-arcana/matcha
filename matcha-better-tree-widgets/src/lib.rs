//! Proposal-based layout and standard widget primitives built on `matcha-better-tree`.
//!
//! Unlike clamping layout models where parents force bounds onto children during
//! measurement, widgets here exchange [`Measured`](matcha_better_tree::metrics::Measured)
//! size ranges (`min <= preferred <= max`) so containers can negotiate space cleanly
//! before committing final placement transforms.

use matcha_better_tree::widget::{Dirty, NextPoll, PollEffect, WidgetPhase};

pub mod control;
pub mod function;
pub mod layout;
pub mod metrics;
pub mod model;
pub mod prelude;

/// Keep the default entry and exit behavior while reporting the widget's work.
fn poll_effect(phase: WidgetPhase, dirty: Dirty, next_poll: NextPoll) -> PollEffect {
    match phase {
        WidgetPhase::PendingEnter => PollEffect::Enter { dirty, next_poll },
        WidgetPhase::Active => PollEffect::Keep { dirty, next_poll },
        WidgetPhase::Exiting => PollEffect::FinishExit,
    }
}

fn poll_dirty(phase: WidgetPhase, dirty: Dirty) -> PollEffect {
    poll_effect(phase, dirty, NextPoll::Wait)
}
