//! Interaction primitives (`ClickArea`, `HoverArea`, `DragArea`, `ScrollView`,
//! `KeyArea`, `TextInput`, `FocusRegion`, `FocusTarget`), [`EventSenderExt`], and postfix
//! [`FunctionExt`] combinators.
//!
//! Wrapper widgets in `function` default to **headless**—emitting no visual chrome—and
//! optionally accept a state-driven `.visual(|state| ...)` resolver (with `PartialEq`-based
//! dirty suppression) and `.clip(bool)` flag so pointer, focus, and keyboard behaviors can
//! either stay purely behavioral or render stateful [`model`](crate::model) visuals directly.
//! [`TextInput`] is likewise a headless leaf editor emitting only its clipped text,
//! selection, and caret primitives (wrap with padding and [`Surface`](crate::model::Surface)
//! for box chrome).
//!
//! `function` is also strictly **mutually independent of [`layout`](crate::layout)**:
//! behavioral widgets never import layout containers, keeping dependency flow clean and
//! avoiding circular coupling between spatial arrangement and interaction state machines.

mod click;
mod drag;
mod event_ext;
mod focus_region;
mod focus_target;
mod hover;
mod key;
mod scroll;
mod text_input;
mod visual_slot;

use std::sync::Arc;

use matcha_better_tree::widget::{FocusHandle, FocusReason, FocusScope, Presence, View};
use utils::MaybeSendSync;

use crate::model::ShapeStyle;

pub use click::{ClickArea, ClickEvent, ClickState};
pub use drag::{DragArea, DragEvent, DragState};
pub use event_ext::EventSenderExt;
pub use focus_region::FocusRegion;
pub use focus_target::FocusTarget;
pub use hover::{HoverArea, HoverEvent, HoverState};
pub use key::{KeyArea, KeyState};
pub(crate) use scroll::apply_smooth_scroll_toggle;
pub use scroll::{
    ScrollAxis, ScrollMetrics, ScrollOffset, ScrollState, ScrollView, SmoothScroll, SmoothScroller,
    WheelOutcome,
};
pub use text_input::{TextInput, TextSelection, TextState};

/// Shared reference-counted callback handle used internally by headless interaction views.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(crate) type SharedCallback<T> = Arc<dyn Fn(T) + Send + Sync + 'static>;

/// Shared reference-counted callback handle used internally by headless interaction views.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
pub(crate) type SharedCallback<T> = Arc<dyn Fn(T) + 'static>;

/// Combined focus [`Presence`] and [`FocusReason`] delivered to focus-change callbacks.
///
/// Bundling presence and origin lets callers distinguish keyboard-driven focus rings
/// ([`Self::is_focus_visible`]) from pointer or programmatic focus transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FocusChange {
    /// Relationship of the focused widget to this node (`None`, `Descendant`, or `Direct`).
    pub presence: Presence,
    /// What triggered this focus transition (`Pointer`, `Keyboard`, or `Programmatic`).
    pub reason: FocusReason,
}

impl FocusChange {
    /// Creates a `FocusChange` from a focus [`Presence`] and [`FocusReason`].
    #[inline]
    #[must_use]
    pub const fn new(presence: Presence, reason: FocusReason) -> Self {
        Self { presence, reason }
    }

    /// Returns `true` when this widget or any of its descendants holds keyboard focus.
    #[inline]
    #[must_use]
    pub const fn is_focused(self) -> bool {
        self.presence.is_within()
    }

    /// Returns `true` only when this widget itself directly holds keyboard focus.
    #[inline]
    #[must_use]
    pub const fn is_direct(self) -> bool {
        self.presence.is_direct()
    }

    /// Returns `true` when focus is within this widget and originated from keyboard navigation.
    #[inline]
    #[must_use]
    pub const fn is_focus_visible(self) -> bool {
        self.presence.is_within() && matches!(self.reason, FocusReason::Keyboard)
    }
}

/// Ergonomic postfix builders for wrapping any [`View`] with headless interaction primitives.
///
/// Postfix combinators wrap **inside-out**: each chained call becomes the parent of the
/// previous view (e.g. `label.padding_all(8.0).surface(bg).on_click(handler)` places
/// `ClickArea` outside `Surface` outside `Padding` outside `label`).
pub trait FunctionExt: View + Sized {
    /// Wraps `self` in a [`ClickArea`] using its bounding rectangle as the hit shape.
    #[must_use]
    fn click_area(self) -> ClickArea<Self, ShapeStyle> {
        ClickArea::new(self)
    }

    /// Wraps `self` in a [`ClickArea`] with a primary-click callback.
    #[must_use]
    fn on_click(
        self,
        callback: impl Fn(ClickEvent) + MaybeSendSync + 'static,
    ) -> ClickArea<Self, ShapeStyle> {
        ClickArea::new(self).on_click(callback)
    }

    /// Wraps `self` in a [`HoverArea`] using its bounding rectangle as the hit shape.
    #[must_use]
    fn hover_area(self) -> HoverArea<Self, ShapeStyle> {
        HoverArea::new(self)
    }

    /// Wraps `self` in a [`DragArea`] using its bounding rectangle as the hit shape.
    #[must_use]
    fn drag_area(self) -> DragArea<Self, ShapeStyle> {
        DragArea::new(self)
    }

    /// Wraps `self` in a [`ScrollView`] with the default vertical scroll axis.
    #[must_use]
    fn scroll_view(self) -> ScrollView<Self> {
        ScrollView::new(self)
    }

    /// Wraps `self` in a vertically scrollable [`ScrollView`].
    #[must_use]
    fn scroll_vertical(self) -> ScrollView<Self> {
        ScrollView::new(self).axis(ScrollAxis::Vertical)
    }

    /// Wraps `self` in a horizontally scrollable [`ScrollView`].
    #[must_use]
    fn scroll_horizontal(self) -> ScrollView<Self> {
        ScrollView::new(self).axis(ScrollAxis::Horizontal)
    }

    /// Wraps `self` in a [`KeyArea`] for keyboard and focus handling.
    #[must_use]
    fn key_area(self) -> KeyArea<Self> {
        KeyArea::new(self)
    }

    /// Wraps `self` in a [`FocusRegion`] declaring a [`FocusScope`] (Tab trapping and/or focus
    /// restoration) for its subtree.
    #[must_use]
    fn focus_region(self, scope: FocusScope) -> FocusRegion<Self> {
        FocusRegion::new(self, scope)
    }

    /// Wraps `self` in a [`FocusTarget`] binding `handle` for programmatic focus requests and
    /// transfers.
    #[must_use]
    fn focus_target(self, handle: FocusHandle) -> FocusTarget<Self> {
        FocusTarget::new(handle, self)
    }
}

impl<V: View + Sized> FunctionExt for V {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn focus_change_helpers_reflect_presence_and_keyboard_reason() {
        let none_kb = FocusChange::new(Presence::None, FocusReason::Keyboard);
        assert!(!none_kb.is_focused());
        assert!(!none_kb.is_direct());
        assert!(!none_kb.is_focus_visible());

        let direct_ptr = FocusChange::new(Presence::Direct, FocusReason::Pointer);
        assert!(direct_ptr.is_focused());
        assert!(direct_ptr.is_direct());
        assert!(!direct_ptr.is_focus_visible());

        let direct_prog = FocusChange::new(Presence::Direct, FocusReason::Programmatic);
        assert!(direct_prog.is_focused());
        assert!(direct_prog.is_direct());
        assert!(!direct_prog.is_focus_visible());

        let direct_kb = FocusChange::new(Presence::Direct, FocusReason::Keyboard);
        assert!(direct_kb.is_focused());
        assert!(direct_kb.is_direct());
        assert!(direct_kb.is_focus_visible());

        let desc_kb = FocusChange::new(Presence::Descendant, FocusReason::Keyboard);
        assert!(desc_kb.is_focused());
        assert!(!desc_kb.is_direct());
        assert!(desc_kb.is_focus_visible());
    }
}
