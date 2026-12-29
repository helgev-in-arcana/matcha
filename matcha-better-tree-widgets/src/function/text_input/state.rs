//! Shared text-editing state handle ([`TextState`]) and UTF-8 byte selection ([`TextSelection`]).
//!
//! [`TextState`] mirrors [`ScrollState`](crate::function::ScrollState) as an externally observable,
//! thread-safe single source of truth for a text input widget. External mutations increment a
//! monotonic revision counter so widgets detect updates in O(1) without racing against in-flight
//! user input, while widget-driven commits hold the internal mutex only for the copy and drop it
//! before any user callback runs.

use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Byte-offset selection range within a UTF-8 text buffer.
///
/// `anchor` marks where the selection started and `focus` marks the active caret end.
/// When `anchor == focus`, the selection is collapsed (an empty caret position).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct TextSelection {
    /// UTF-8 byte offset where the selection began.
    pub anchor: usize,
    /// UTF-8 byte offset of the active caret end.
    pub focus: usize,
}

impl TextSelection {
    /// Creates a collapsed selection (caret) at `offset`.
    #[inline]
    #[must_use]
    pub const fn collapsed(offset: usize) -> Self {
        Self {
            anchor: offset,
            focus: offset,
        }
    }

    /// Creates a selection spanning from `anchor` to `focus`.
    #[inline]
    #[must_use]
    pub const fn new(anchor: usize, focus: usize) -> Self {
        Self { anchor, focus }
    }

    /// Returns `true` when `anchor == focus` (no text is selected).
    #[inline]
    #[must_use]
    pub const fn is_collapsed(self) -> bool {
        self.anchor == self.focus
    }

    /// Returns the smaller (leading) byte offset of the selection.
    #[inline]
    #[must_use]
    pub const fn start(self) -> usize {
        if self.anchor <= self.focus {
            self.anchor
        } else {
            self.focus
        }
    }

    /// Returns the larger (trailing) byte offset of the selection.
    #[inline]
    #[must_use]
    pub const fn end(self) -> usize {
        if self.anchor >= self.focus {
            self.anchor
        } else {
            self.focus
        }
    }

    /// Returns the ordered byte range `self.start()..self.end()`.
    #[inline]
    #[must_use]
    pub const fn range(self) -> Range<usize> {
        self.start()..self.end()
    }

    /// Clamps both `anchor` and `focus` to valid UTF-8 character boundaries within `text`,
    /// never splitting a `\r\n` (CRLF) pair.
    #[inline]
    #[must_use]
    pub fn clamped(self, text: &str) -> Self {
        Self {
            anchor: clamp_selection_boundary(text, self.anchor),
            focus: clamp_selection_boundary(text, self.focus),
        }
    }
}

#[derive(Debug, Default)]
struct TextStateInner {
    text: String,
    selection: TextSelection,
    revision: u64,
    // The last revision that changed the text, regardless of subsequent selection changes.
    text_revision: u64,
}

impl TextStateInner {
    fn advance(&mut self, text_changed: bool) {
        self.revision = self.revision.wrapping_add(1);
        if text_changed {
            self.text_revision = self.revision;
        }
    }
}

pub(super) struct TextUpdate {
    pub text: Option<String>,
    pub selection: TextSelection,
    pub revision: u64,
}

/// Shared, thread-safe handle holding text content and selection as a single source of truth.
///
/// Mutating a `TextState` externally bumps an internal revision counter that bound widgets observe
/// in O(1) during `apply` and `poll`.
#[derive(Clone, Debug)]
pub struct TextState {
    inner: Arc<Mutex<TextStateInner>>,
}

impl Default for TextState {
    fn default() -> Self {
        Self::new()
    }
}

impl TextState {
    /// Creates an empty `TextState` with a collapsed caret at byte `0`.
    #[must_use]
    pub fn new() -> Self {
        Self::with_text(String::new())
    }

    /// Creates a `TextState` initialized with `text` and a collapsed caret at the end of `text`.
    #[must_use]
    pub fn with_text(text: impl Into<String>) -> Self {
        let text = text.into();
        let end = text.len();
        Self {
            inner: Arc::new(Mutex::new(TextStateInner {
                text,
                selection: TextSelection::collapsed(end),
                ..TextStateInner::default()
            })),
        }
    }

    /// Returns a cloned snapshot of the current text.
    #[must_use]
    pub fn text(&self) -> String {
        self.lock_inner().text.clone()
    }

    /// Invokes `f` with a borrowed `&str` view of the current text without cloning.
    ///
    /// Callers must not reentrantly lock this same `TextState` from inside `f`.
    pub fn with_str<R>(&self, f: impl FnOnce(&str) -> R) -> R {
        let inner = self.lock_inner();
        f(&inner.text)
    }

    /// Returns the length of the current text in UTF-8 bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lock_inner().text.len()
    }

    /// Returns `true` when the current text contains zero bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lock_inner().text.is_empty()
    }

    /// Returns the current [`TextSelection`].
    #[must_use]
    pub fn selection(&self) -> TextSelection {
        self.lock_inner().selection
    }

    /// Replaces the text if it differs from the current text, clamping the selection and bumping
    /// the internal revision counter.
    pub fn set_text(&self, text: impl Into<String>) {
        let next = text.into();
        let mut inner = self.lock_inner();
        if inner.text != next {
            inner.text = next;
            inner.selection = inner.selection.clamped(&inner.text);
            inner.advance(true);
        }
    }

    /// Sets the selection (clamped to valid UTF-8 character boundaries of the current text) and
    /// bumps the internal revision counter if it changed.
    pub fn set_selection(&self, selection: TextSelection) {
        let mut inner = self.lock_inner();
        let clamped = selection.clamped(&inner.text);
        if inner.selection != clamped {
            inner.selection = clamped;
            inner.advance(false);
        }
    }

    /// Clears the text to the empty string and collapses the selection to byte `0`.
    pub fn clear(&self) {
        self.set_text("");
    }

    #[cfg(test)]
    fn revision(&self) -> u64 {
        self.lock_inner().revision
    }

    /// Read one consistent update for an existing binding. Only revisions since
    /// the last text change can reuse the local buffer. On counter wrap, fall
    /// back to sending the text until the revisions are ordered again.
    pub(super) fn changes_since(&self, seen: u64) -> Option<TextUpdate> {
        let inner = self.lock_inner();
        if seen == inner.revision {
            return None;
        }
        let same_text = (inner.text_revision..=inner.revision).contains(&seen);
        Some(TextUpdate {
            text: (!same_text).then(|| inner.text.clone()),
            selection: inner.selection,
            revision: inner.revision,
        })
    }

    /// Returns an atomic `(text, selection, revision)` snapshot.
    #[must_use]
    pub(super) fn snapshot(&self) -> (String, TextSelection, u64) {
        let inner = self.lock_inner();
        (inner.text.clone(), inner.selection, inner.revision)
    }

    /// Commit a widget edit or return the current snapshot on a revision conflict.
    /// A selection-only edit passes no text, so it need not scan or copy the buffer.
    pub(super) fn commit_from_widget(
        &self,
        expected_revision: u64,
        text: Option<&str>,
        selection: TextSelection,
    ) -> Result<u64, (String, TextSelection, u64)> {
        let mut inner = self.lock_inner();
        if inner.revision != expected_revision {
            return Err((inner.text.clone(), inner.selection, inner.revision));
        }
        let replacement = text.filter(|&text| text != inner.text);
        if let Some(text) = replacement {
            inner.text.clear();
            inner.text.push_str(text);
        }
        let clamped = selection.clamped(&inner.text);
        if replacement.is_some() || inner.selection != clamped {
            inner.selection = clamped;
            inner.advance(replacement.is_some());
        }
        Ok(inner.revision)
    }

    /// Returns `true` when two handles point to the exact same underlying allocation.
    #[inline]
    #[must_use]
    pub(super) fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    #[inline]
    fn lock_inner(&self) -> MutexGuard<'_, TextStateInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Returns the greatest valid UTF-8 character boundary in `s` that is `<= byte_index`,
/// snapping back by 1 byte if the index falls directly between `\r` and `\n` of a CRLF pair.
#[inline]
#[must_use]
pub(super) fn clamp_selection_boundary(s: &str, byte_index: usize) -> usize {
    let idx = s.floor_char_boundary(byte_index);
    let bytes = s.as_bytes();
    if idx > 0 && idx < bytes.len() && bytes[idx - 1] == b'\r' && bytes[idx] == b'\n' {
        idx - 1
    } else {
        idx
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_state_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync + 'static>() {}
        assert_send_sync::<TextState>();
        assert_send_sync::<TextSelection>();
    }

    #[test]
    fn selection_constructors_ordering_and_clamping() {
        let collapsed = TextSelection::collapsed(4);
        assert!(collapsed.is_collapsed());
        assert_eq!(collapsed.start(), 4);
        assert_eq!(collapsed.end(), 4);
        assert_eq!(collapsed.range(), 4..4);

        let forward = TextSelection::new(2, 7);
        assert!(!forward.is_collapsed());
        assert_eq!(forward.start(), 2);
        assert_eq!(forward.end(), 7);
        assert_eq!(forward.range(), 2..7);

        let backward = TextSelection::new(9, 3);
        assert!(!backward.is_collapsed());
        assert_eq!(backward.start(), 3);
        assert_eq!(backward.end(), 9);
        assert_eq!(backward.range(), 3..9);

        // Multi-byte UTF-8: 'あ' is 0..3, 'い' is 3..6, '!' is 6..7.
        let s = "あい!";
        assert_eq!(
            TextSelection::new(2, 5).clamped(s),
            TextSelection::new(0, 3)
        );
        assert_eq!(
            TextSelection::new(100, 1).clamped(s),
            TextSelection::new(7, 0)
        );
        assert_eq!(
            TextSelection::new(3, 6).clamped(s),
            TextSelection::new(3, 6)
        );
        assert_eq!(
            TextSelection::new(5, 10).clamped(""),
            TextSelection::collapsed(0)
        );

        // CRLF guard: index landing between '\r' (1) and '\n' (2) snaps down to '\r' (1).
        let crlf = "a\r\nb";
        assert_eq!(
            TextSelection::collapsed(2).clamped(crlf),
            TextSelection::collapsed(1)
        );
        assert_eq!(
            TextSelection::new(2, 3).clamped(crlf),
            TextSelection::new(1, 3)
        );
        // Standalone '\r' or '\n' are unaffected.
        assert_eq!(
            TextSelection::new(1, 2).clamped("a\rb"),
            TextSelection::new(1, 2)
        );
        assert_eq!(
            TextSelection::new(1, 2).clamped("a\nb"),
            TextSelection::new(1, 2)
        );
    }

    #[test]
    fn text_state_defaults_initialization_and_accessors() {
        let empty = TextState::default();
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.text(), "");
        assert_eq!(empty.selection(), TextSelection::collapsed(0));
        assert_eq!(empty.revision(), 0);

        let state = TextState::with_text("こんにちは");
        assert!(!state.is_empty());
        assert_eq!(state.len(), "こんにちは".len());
        assert_eq!(state.text(), "こんにちは");
        assert_eq!(state.with_str(|s| s.chars().count()), 5);
        assert_eq!(
            state.selection(),
            TextSelection::collapsed("こんにちは".len())
        );
        assert_eq!(state.revision(), 0);
    }

    #[test]
    fn text_state_revision_tracking_and_clamping() {
        let state = TextState::with_text("abcdef");
        let clone = state.clone();
        let other = TextState::with_text("abcdef");
        assert!(state.ptr_eq(&clone));
        assert!(!state.ptr_eq(&other));

        // No-op set_text does not bump revision.
        state.set_text("abcdef");
        assert_eq!(state.revision(), 0);

        // No-op set_selection does not bump revision.
        state.set_selection(TextSelection::collapsed(6));
        assert_eq!(state.revision(), 0);

        // Changing selection clamps to char boundaries and bumps revision.
        state.set_selection(TextSelection::new(1, 99));
        assert_eq!(state.selection(), TextSelection::new(1, 6));
        assert_eq!(state.revision(), 1);

        // Changing text clamps existing selection and bumps revision.
        state.set_text("あ");
        assert_eq!(state.text(), "あ");
        assert_eq!(state.selection(), TextSelection::new(0, 3));
        assert_eq!(state.revision(), 2);

        // Clamping a mid-char selection lands on char boundaries.
        state.set_selection(TextSelection::new(1, 2));
        assert_eq!(state.selection(), TextSelection::collapsed(0));
        assert_eq!(state.revision(), 3);

        // clear() sets empty text, collapses selection, bumps revision; repeated clear is a no-op.
        state.clear();
        assert!(state.is_empty());
        assert_eq!(state.selection(), TextSelection::collapsed(0));
        assert_eq!(state.revision(), 4);

        state.clear();
        assert_eq!(state.revision(), 4);
    }

    #[test]
    fn commit_from_widget_and_selection_enforce_revision_checks() {
        let state = TextState::with_text("hello");
        assert_eq!(
            state.snapshot(),
            ("hello".to_owned(), TextSelection::collapsed(5), 0)
        );

        // Identical commit with matching revision succeeds without bumping revision.
        let r0 = state.commit_from_widget(0, Some("hello"), TextSelection::collapsed(5));
        assert_eq!(r0, Ok(0));

        // Selection-only commit succeeds in O(1) and bumps revision.
        let r1 = state.commit_from_widget(0, None, TextSelection::new(0, 5));
        assert_eq!(r1, Ok(1));
        assert_eq!(state.selection(), TextSelection::new(0, 5));

        // No-op selection commit does not bump revision.
        assert_eq!(
            state.commit_from_widget(1, None, TextSelection::new(0, 5)),
            Ok(1)
        );

        // Text + out-of-bounds selection clamps cleanly and bumps revision.
        let r2 = state.commit_from_widget(1, Some("日本"), TextSelection::new(1, 99));
        assert_eq!(r2, Ok(2));
        assert_eq!(
            state.snapshot(),
            ("日本".to_owned(), TextSelection::new(0, 6), 2)
        );

        // External write bumps revision to 3; stale widget commits fail without overwriting!
        state.set_text("external");
        assert_eq!(state.revision(), 3);

        let stale_text = state.commit_from_widget(2, Some("stale"), TextSelection::collapsed(5));
        assert_eq!(
            stale_text,
            Err(("external".to_owned(), TextSelection::new(0, 6), 3))
        );
        assert_eq!(state.text(), "external");
        assert_eq!(state.revision(), 3);

        let stale_sel = state.commit_from_widget(2, None, TextSelection::collapsed(1));
        assert_eq!(
            stale_sel,
            Err(("external".to_owned(), TextSelection::new(0, 6), 3))
        );
        assert_eq!(state.selection(), TextSelection::new(0, 6));
        assert_eq!(state.revision(), 3);
    }

    #[test]
    fn selection_updates_omit_text_only_for_up_to_date_readers() {
        let state = TextState::with_text("abc");
        assert!(state.changes_since(0).is_none());
        state.set_selection(TextSelection::collapsed(0));
        let first = state.changes_since(0).expect("selection");
        assert_eq!(first.text, None);
        assert_eq!(first.selection, TextSelection::collapsed(0));

        state.set_text("xyz");
        let second = state.changes_since(first.revision).expect("text");
        state.set_selection(TextSelection::collapsed(2));
        let recent = state.changes_since(second.revision).expect("selection");
        let stale = state
            .changes_since(first.revision)
            .expect("text and selection");
        assert_eq!(recent.text, None);
        assert_eq!(stale.text.as_deref(), Some("xyz"));
        assert_eq!(stale.selection, recent.selection);
        assert_eq!(stale.revision, recent.revision);

        let revision = state
            .commit_from_widget(recent.revision, Some("日本"), TextSelection::collapsed(0))
            .expect("edit from another widget");
        let edit = state.changes_since(recent.revision).expect("widget text");
        assert_eq!(edit.text.as_deref(), Some("日本"));
        state
            .commit_from_widget(revision, None, TextSelection::collapsed(3))
            .expect("selection");
        let selection = state.changes_since(revision).expect("selection");
        assert!(selection.text.is_none());
    }

    #[test]
    fn poisoned_mutex_recovers_cleanly() {
        let state = TextState::with_text("safe");
        let poisoned = state.clone();
        let result = std::panic::catch_unwind(move || {
            poisoned.with_str(|_| {
                panic!("simulated panic while holding TextState lock");
            });
        });
        assert!(result.is_err());

        // Subsequent reads and mutations recover via PoisonError::into_inner.
        assert_eq!(state.text(), "safe");
        state.set_text("recovered");
        assert_eq!(state.text(), "recovered");
        assert_eq!(state.revision(), 1);
    }
}
