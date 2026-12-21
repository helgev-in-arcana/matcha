//! Shared uncontrolled popup state (`PopupState`), option navigation, and widget-pass helpers.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::Bounds;
use matcha_better_tree::widget::{Dirty, MouseRay, NextPoll, PollEffect, UiId};
use matcha_window::event::device_event::{Key, KeyInput, NamedKey};

use crate::model::resources::has_positive_xy;

use super::SelectOption;

/// Internal uncontrolled popup state synchronized between trigger, backdrop, and menu widgets.
#[derive(Debug, Default)]
struct PopupInner {
    open: bool,
    active_index: Option<usize>,
    request_popup_focus: bool,
    trigger_id: Option<UiId>,
}

/// Thread-safe handle encapsulating all trigger <-> popup state and focus handoff invariants.
#[derive(Clone, Debug, Default)]
pub struct PopupState {
    inner: Arc<Mutex<PopupInner>>,
}

impl PopupState {
    /// Creates a fresh closed [`PopupState`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, PopupInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Records the retained trigger widget's [`UiId`] for owner-only focus return on close.
    pub fn set_trigger_id(&self, id: Option<UiId>) {
        self.lock().trigger_id = id;
    }

    /// Returns whether the dropdown menu is currently open.
    #[must_use]
    pub fn is_open(&self) -> bool {
        self.lock().open
    }

    /// Opens the dropdown menu, seeding `active_index` and requesting popup focus.
    pub fn open(&self, initial_active: Option<usize>) {
        let mut inner = self.lock();
        inner.open = true;
        inner.active_index = initial_active;
        inner.request_popup_focus = true;
    }

    /// Toggles the dropdown open state from the trigger.
    pub fn toggle(&self, initial_active: Option<usize>) {
        let mut inner = self.lock();
        if inner.open {
            inner.open = false;
            inner.request_popup_focus = false;
        } else {
            inner.open = true;
            inner.active_index = initial_active;
            inner.request_popup_focus = true;
        }
    }

    /// Closes the dropdown without moving focus (used when the control becomes disabled).
    pub fn close_silently(&self) {
        let mut inner = self.lock();
        inner.open = false;
        inner.request_popup_focus = false;
    }

    /// Closes the dropdown from the overlay and transfers keyboard focus back to the trigger
    /// if the caller still owns focus within the popup.
    pub fn dismiss(&self, ctx: &mut Context<'_>) {
        let trigger_id = {
            let mut inner = self.lock();
            inner.open = false;
            inner.request_popup_focus = false;
            inner.trigger_id
        };
        if let Some(id) = trigger_id {
            ctx.transfer_focus_id(id);
        }
    }

    /// Records the chosen option index, closes the dropdown, and transfers keyboard focus
    /// back to the trigger if the caller still owns focus within the popup.
    pub fn commit_and_close(&self, idx: usize, ctx: &mut Context<'_>) {
        let trigger_id = {
            let mut inner = self.lock();
            inner.open = false;
            inner.active_index = Some(idx);
            inner.request_popup_focus = false;
            inner.trigger_id
        };
        if let Some(id) = trigger_id {
            ctx.transfer_focus_id(id);
        }
    }

    /// Updates the keyboard-highlighted option index while open.
    pub fn set_active(&self, active: Option<usize>) {
        self.lock().active_index = active;
    }

    /// Reads `(open, active_index, take_popup_focus)` for the menu widget's `poll` pass.
    #[must_use]
    pub fn poll_menu(&self) -> (bool, Option<usize>, bool) {
        let mut inner = self.lock();
        let take_focus = inner.open && inner.request_popup_focus;
        if take_focus {
            inner.request_popup_focus = false;
        }
        (inner.open, inner.active_index, take_focus)
    }
}

#[inline]
#[must_use]
pub fn is_option_enabled(options: &[SelectOption], idx: usize) -> bool {
    options.get(idx).is_some_and(|opt| !opt.disabled)
}

#[must_use]
pub fn first_enabled_option(options: &[SelectOption]) -> Option<usize> {
    options.iter().position(|opt| !opt.disabled)
}

#[must_use]
pub fn last_enabled_option(options: &[SelectOption]) -> Option<usize> {
    options.iter().rposition(|opt| !opt.disabled)
}

#[must_use]
pub fn initial_active_index(options: &[SelectOption], selected: Option<usize>) -> Option<usize> {
    selected
        .filter(|&i| is_option_enabled(options, i))
        .or_else(|| first_enabled_option(options))
}

#[must_use]
pub fn sanitize_active_index(
    options: &[SelectOption],
    active: Option<usize>,
    selected: Option<usize>,
) -> Option<usize> {
    active
        .filter(|&i| is_option_enabled(options, i))
        .or_else(|| initial_active_index(options, selected))
}

#[must_use]
pub fn next_enabled_option(options: &[SelectOption], from: Option<usize>) -> Option<usize> {
    let len = options.len();
    if len == 0 {
        return None;
    }
    let Some(start) = from.filter(|&i| i < len) else {
        return first_enabled_option(options);
    };
    for idx in (start + 1)..len {
        if is_option_enabled(options, idx) {
            return Some(idx);
        }
    }
    is_option_enabled(options, start)
        .then_some(start)
        .or_else(|| last_enabled_option(options))
}

#[must_use]
pub fn prev_enabled_option(options: &[SelectOption], from: Option<usize>) -> Option<usize> {
    let len = options.len();
    if len == 0 {
        return None;
    }
    let Some(start) = from.filter(|&i| i < len) else {
        return last_enabled_option(options);
    };
    for idx in (0..start).rev() {
        if is_option_enabled(options, idx) {
            return Some(idx);
        }
    }
    is_option_enabled(options, start)
        .then_some(start)
        .or_else(|| first_enabled_option(options))
}

#[inline]
#[must_use]
pub fn has_command_modifier(key: &KeyInput) -> bool {
    key.ctrl_held() || key.alt_held() || key.super_held()
}

#[inline]
#[must_use]
pub fn is_space_key(key: &Key) -> bool {
    matches!(key, Key::Character(s) if s == " ")
}

#[inline]
#[must_use]
pub fn is_confirm_key(key: &Key) -> bool {
    matches!(key, Key::Named(NamedKey::Enter)) || is_space_key(key)
}

#[inline]
pub fn combine_poll_dirty(effect: PollEffect, extra_dirty: Dirty) -> PollEffect {
    match effect {
        PollEffect::Keep { dirty, .. } => PollEffect::Keep {
            dirty: dirty | extra_dirty,
            next_poll: NextPoll::Wait,
        },
        PollEffect::Enter { dirty, .. } => PollEffect::Enter {
            dirty: dirty | extra_dirty,
            next_poll: NextPoll::Wait,
        },
        PollEffect::FinishExit => PollEffect::FinishExit,
    }
}

#[inline]
#[must_use]
pub fn rect_hit_test(bounds: Bounds, ray: MouseRay) -> bool {
    has_positive_xy(bounds)
        && bounds.z >= 0.0
        && ray
            .intersect_xy()
            .is_some_and(|[x, y]| (0.0..=bounds.x).contains(&x) && (0.0..=bounds.y).contains(&y))
}
