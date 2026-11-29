//! Input policies, focus/pointer presence, IME configuration, and event result value types.

use super::lifecycle::Dirty;

/// Controls how pointer hit-testing evaluates a widget and its descendants.
///
/// Target resolution uses `HitPolicy` together with [`super::Widget::hit_test`] to select one
/// target node before event dispatch. Once a target is chosen, [`super::Widget::preview_input`]
/// and [`super::Widget::input`] still traverse every ancestor along the root-to-target path,
/// regardless of an ancestor's `HitPolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HitPolicy {
    clip_children: bool,
    hit_self: bool,
}

impl HitPolicy {
    /// Do not clip descendants and do not hit this widget itself.
    ///
    /// Descendants are still hit-tested, and events targeting a descendant still bubble
    /// through this widget.
    pub const PASSTHROUGH: Self = Self::new(false, false);

    /// Do not clip descendants; hit this widget itself when no descendant is hit and
    /// [`super::Widget::hit_test`] returns `true`.
    pub const OPAQUE: Self = Self::new(false, true);

    /// Clip descendants to [`super::Widget::hit_test`], and do not hit this widget itself.
    pub const CLIP_PASSTHROUGH: Self = Self::new(true, false);

    /// Clip descendants to [`super::Widget::hit_test`], and hit this widget itself when no
    /// descendant is hit and [`super::Widget::hit_test`] returns `true`.
    pub const CLIP_OPAQUE: Self = Self::new(true, true);

    /// Construct a policy from its child-clipping and self-hit flags.
    #[must_use]
    pub const fn new(clip_children: bool, hit_self: bool) -> Self {
        Self {
            clip_children,
            hit_self,
        }
    }

    /// Whether descendants are skipped when [`super::Widget::hit_test`] returns `false`.
    #[must_use]
    pub const fn clips_children(self) -> bool {
        self.clip_children
    }

    /// Whether this widget can be selected as the hit target when no descendant is hit.
    #[must_use]
    pub const fn hits_self(self) -> bool {
        self.hit_self
    }
}

impl Default for HitPolicy {
    fn default() -> Self {
        Self::PASSTHROUGH
    }
}

/// Controls whether a widget can receive keyboard focus and participate in Tab traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FocusPolicy {
    /// Widget cannot receive focus and is skipped by Tab traversal.
    #[default]
    None,
    /// Widget can receive focus (e.g. via pointer click or `Context::request_focus`),
    /// but is skipped by Tab traversal.
    Focusable,
    /// Widget can receive focus and participates in Tab / Shift+Tab traversal.
    TabStop,
}

impl FocusPolicy {
    /// Whether this widget can receive keyboard focus.
    #[must_use]
    pub const fn is_focusable(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Whether this widget participates in Tab / Shift+Tab traversal.
    #[must_use]
    pub const fn is_tab_stop(self) -> bool {
        matches!(self, Self::TabStop)
    }
}

/// Relationship of a pointer, active press, or keyboard focus target to a widget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Presence {
    /// Neither this widget nor any descendant is targeted.
    #[default]
    None,
    /// A descendant of this widget is targeted, not this widget directly.
    Descendant,
    /// This widget itself is the direct target.
    Direct,
}

impl Presence {
    /// Returns `true` when this widget or any of its descendants is targeted.
    #[must_use]
    pub const fn is_within(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Returns `true` only when this widget itself is the direct target.
    #[must_use]
    pub const fn is_direct(self) -> bool {
        matches!(self, Self::Direct)
    }
}

/// What caused a widget's focus state to change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FocusReason {
    Pointer,
    Keyboard,
    Programmatic,
}

/// Declarative IME configuration returned by [`super::Widget::ime`] for a focused widget.
/// `position` and `size` specify the widget-local caret/preedit rectangle for OS candidate placement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImeConfig {
    pub position: [f32; 2],
    pub size: [f32; 2],
}

/// Framework-synthesized state transition delivered to [`super::Widget::notify`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WidgetEvent {
    /// This widget's hover presence changed.
    HoverChanged(Presence),
    /// This widget's active (pointer-pressed) presence changed.
    ActiveChanged(Presence),
    /// This widget's keyboard focus presence changed.
    FocusChanged {
        presence: Presence,
        reason: FocusReason,
    },
    /// A previously held [`PointerCapture`] was forcibly revoked.
    CaptureLost,
}

/// Per-event pointer capture lease returned in [`InputResult::capture`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PointerCapture {
    /// Do not hold pointer capture (releases any existing lease held by this widget).
    #[default]
    None,
    /// Exclusively route subsequent pointer move and click events directly to this widget,
    /// suppressing normal hit-testing and hover updates for other widgets.
    Exclusive,
    /// Receive subsequent pointer move and click events even outside this widget's bounds
    /// while allowing normal hit-testing and hover updates for other widgets.
    Shared,
}

/// Whether the current event should reach further widgets or the next dispatch phase.
/// This does not capture future pointer events or affect cache invalidation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Propagation {
    Continue,
    Stop,
}

/// Local state changes, event propagation, and pointer capture lease are independent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub struct InputEffect {
    pub dirty: Dirty,
    pub propagation: Propagation,
    pub capture: PointerCapture,
}

impl Default for InputEffect {
    fn default() -> Self {
        Self {
            dirty: Dirty::empty(),
            propagation: Propagation::Continue,
            capture: PointerCapture::None,
        }
    }
}
