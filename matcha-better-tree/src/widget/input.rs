//! Input policies, focus/pointer presence, IME configuration, and event result value types.

use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};

use super::lifecycle::Dirty;
use crate::arena::Id as NodeId;

/// Participation in pointer targeting, keyboard navigation and focus requests.
/// A handle may identify a non-focusable wrapper around a focusable descendant.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct InputPolicy {
    pub hit: HitPolicy,
    pub focus: FocusPolicy,
    pub scope: FocusScope,
    pub handle: Option<FocusHandle>,
}

/// Controls how pointer hit-testing evaluates a widget and its descendants.
///
/// Target resolution uses `HitPolicy` together with [`super::WidgetInput::hit_test`] to select one
/// target node before event dispatch. Once a target is chosen, [`super::WidgetInput::preview_input`]
/// and [`super::WidgetInput::input`] still traverse every ancestor along the root-to-target path,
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
    /// [`super::WidgetInput::hit_test`] returns `Some(t)`.
    pub const OPAQUE: Self = Self::new(false, true);

    /// Clip descendants to [`super::WidgetInput::hit_test`], and do not hit this widget itself.
    pub const CLIP_PASSTHROUGH: Self = Self::new(true, false);

    /// Clip descendants to [`super::WidgetInput::hit_test`], and hit this widget itself when no
    /// descendant is hit and [`super::WidgetInput::hit_test`] returns `Some(t)`.
    pub const CLIP_OPAQUE: Self = Self::new(true, true);

    /// Construct a policy from its child-clipping and self-hit flags.
    #[must_use]
    pub const fn new(clip_children: bool, hit_self: bool) -> Self {
        Self {
            clip_children,
            hit_self,
        }
    }

    /// Whether descendants are skipped when [`super::WidgetInput::hit_test`] returns `None`.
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
    /// Widget cannot be directly focused, but delegates pointer press and programmatic
    /// focus requests to its first focusable descendant.
    Delegate,
}

impl FocusPolicy {
    /// Whether this widget can directly receive keyboard focus.
    #[must_use]
    pub const fn is_focusable(self) -> bool {
        matches!(self, Self::Focusable | Self::TabStop)
    }

    /// Whether this widget participates in Tab / Shift+Tab traversal.
    #[must_use]
    pub const fn is_tab_stop(self) -> bool {
        matches!(self, Self::TabStop)
    }

    /// Whether this widget delegates focus acquisition to its first focusable descendant.
    #[must_use]
    pub const fn is_delegate(self) -> bool {
        matches!(self, Self::Delegate)
    }
}

/// Configures focus scoping behavior (Tab trapping and focus restoration) for a widget subtree.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FocusScope {
    /// Restrict Tab / Shift+Tab traversal to descendants within this widget's subtree.
    pub trap: bool,
    /// Remember the previously focused widget when focus enters this subtree, and restore it
    /// when this scope becomes inactive or unmounts while still holding focus.
    pub restore_focus: bool,
}

impl FocusScope {
    /// No focus trapping or restoration (the default).
    pub const NONE: Self = Self::new(false, false);
    /// Trap Tab / Shift+Tab within this subtree without automatic focus restoration.
    pub const TRAP: Self = Self::new(true, false);
    /// Restore prior focus when this scope closes, without trapping Tab traversal.
    pub const RESTORE: Self = Self::new(false, true);
    /// Both trap Tab traversal and restore prior focus on close (typical for modal dialogs).
    pub const MODAL: Self = Self::new(true, true);

    /// Construct a focus scope from its trap and restore flags.
    #[must_use]
    pub const fn new(trap: bool, restore_focus: bool) -> Self {
        Self {
            trap,
            restore_focus,
        }
    }
}

/// Globally unique, lightweight handle identifying a widget for cross-subtree programmatic
/// focus acquisition or transfer via [`Context::request_focus_for`](crate::context::Context::request_focus_for)
/// and [`Context::transfer_focus_for`](crate::context::Context::transfer_focus_for).
///
/// Bind a handle to a widget through [`InputPolicy::handle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FocusHandle(NonZeroU64);

// `Default` is intentionally omitted so callers allocate handles explicitly with `FocusHandle::new()`
// instead of accidentally creating mismatched throwaway handles via `#[derive(Default)]`.
#[allow(clippy::new_without_default)]
impl FocusHandle {
    /// Allocate a fresh unique [`FocusHandle`].
    #[must_use]
    pub fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        loop {
            let raw = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            if let Some(id) = NonZeroU64::new(raw) {
                return Self(id);
            }
        }
    }
}

/// Opaque generational identifier for a retained widget node within its owning UI.
///
/// Obtained from [`Context::node_id`](crate::context::Context::node_id) or
/// [`Context::focused_id`](crate::context::Context::focused_id). A `UiId` belongs strictly
/// to the UI that issued it. Do not pass it to another UI or reuse it after clearing the tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UiId(NodeId);

impl UiId {
    #[must_use]
    pub(crate) const fn from_node_id(id: NodeId) -> Self {
        Self(id)
    }

    #[must_use]
    pub(crate) const fn node_id(self) -> NodeId {
        self.0
    }
}

/// Relationship of the hover, pointer press, or keyboard focus target to a widget.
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

/// Declarative IME configuration returned by [`super::WidgetInput::ime`] for a focused widget.
/// `position` and `size` specify the widget-local caret/preedit rectangle for OS candidate placement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImeConfig {
    pub position: [f32; 2],
    pub size: [f32; 2],
}

/// Framework state transitions delivered to [`super::WidgetInput::notify`].
///
/// Pointer notifications describe changes to targeting or capture. They are
/// independent of [`Propagation`]. A widget may receive one even if a parent
/// intercepts the corresponding [`super::DeviceEvent`] during preview.
/// Use [`super::WidgetInput::input`] for coordinates, individual buttons and gestures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WidgetEvent {
    /// Sent to all live widgets in parent-first order, including inactive subtrees,
    /// nested windows and detached layers.
    AppLifecycle(super::AppLifecycle),
    /// This widget's relationship to the hover target changed. Layout changes
    /// can trigger this under a stationary pointer. Moving between two descendants
    /// leaves [`Presence::Descendant`] unchanged.
    HoverChanged(Presence),
    /// The pointer press started on this widget or a descendant, or ended.
    /// The target stays fixed across movement and additional button presses.
    /// The last button release, loss of window focus or an invalidated press
    /// path clears it. This neither confirms a click nor grants pointer capture.
    PressedChanged(Presence),
    /// This widget's keyboard focus presence changed.
    FocusChanged {
        presence: Presence,
        reason: FocusReason,
    },
    /// A previously held [`PointerCapture`] was forcibly revoked. Cancel any
    /// gesture that depends on it, since a release event may never arrive.
    /// Voluntarily returning [`PointerCapture::None`] does not send this event.
    CaptureLost,
}

/// Per-event pointer capture lease returned in [`InputEffect::capture`].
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

impl InputEffect {
    /// Stop this event's propagation. [PointerCapture::None] releases any capture.
    pub const fn stop(dirty: Dirty, capture: PointerCapture) -> Self {
        Self {
            dirty,
            propagation: Propagation::Stop,
            capture,
        }
    }

    /// Continue this event's propagation. [PointerCapture::None] releases any capture.
    pub const fn propagate(dirty: Dirty, capture: PointerCapture) -> Self {
        Self {
            dirty,
            propagation: Propagation::Continue,
            capture,
        }
    }
}

impl Default for InputEffect {
    fn default() -> Self {
        Self::propagate(Dirty::empty(), PointerCapture::None)
    }
}
