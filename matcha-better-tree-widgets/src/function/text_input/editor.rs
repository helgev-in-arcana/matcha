//! Pure text-editing buffer, cursor/selection state machine, and IME display synthesis.
//!
//! [`TextEditBuffer`] encapsulates UTF-8 safe editing mutations, word/line selection, visual and
//! vertical caret navigation (with preserved `desired_x`), and inline IME preedit composition
//! without any dependency on widgets, layout containers, or windowing events.

use std::ops::Range;

use crate::model::{TextAffinity, TextCursor, TextLayout, TextSpan, TextStyle};

use super::state::{TextSelection, clamp_selection_boundary, floor_char_boundary};

/// Minimum vertical delta in logical pixels that distinguishes two visual lines when checking
/// whether [`TextLayout::move_cursor_up`] or [`TextLayout::move_cursor_down`] crossed a line.
const LINE_Y_EPSILON: f32 = 1e-2;

/// Active Input Method Editor (IME) preedit composition string and optional sub-selection range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ImePreedit {
    /// Uncommitted composition text displayed inline at the active insertion point.
    pub text: String,
    /// Optional `(start, end)` byte range inside `text` highlighting the active clause or cursor.
    pub cursor: Option<(usize, usize)>,
}

/// Pure, self-contained editing buffer maintaining UTF-8 invariants across text, selection,
/// visual line affinity, IME composition state, and preferred horizontal column (`desired_x`).
#[derive(Debug, Clone, Default)]
pub(super) struct TextEditBuffer {
    text: String,
    selection: TextSelection,
    affinity: TextAffinity,
    preedit: Option<ImePreedit>,
    desired_x: Option<f32>,
}

impl TextEditBuffer {
    /// Creates an editing buffer with `text` and a collapsed caret at the end of `text`.
    #[must_use]
    pub(super) fn new(text: String) -> Self {
        let end = text.len();
        Self {
            text,
            selection: TextSelection::collapsed(end),
            affinity: TextAffinity::Downstream,
            preedit: None,
            desired_x: None,
        }
    }

    /// Creates an editing buffer with `text` and `selection` clamped to valid UTF-8 boundaries.
    #[must_use]
    pub(super) fn with_selection(text: String, selection: TextSelection) -> Self {
        let selection = selection.clamped(&text);
        Self {
            text,
            selection,
            affinity: TextAffinity::Downstream,
            preedit: None,
            desired_x: None,
        }
    }

    /// Returns the committed text slice (excluding any active IME preedit).
    #[inline]
    #[must_use]
    pub(super) fn text(&self) -> &str {
        &self.text
    }

    /// Returns the active [`TextSelection`] within [`Self::text`].
    #[inline]
    #[must_use]
    pub(super) fn selection(&self) -> TextSelection {
        self.selection
    }

    /// Returns the active caret's visual line-wrap [`TextAffinity`].
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(super) fn affinity(&self) -> TextAffinity {
        self.affinity
    }

    /// Returns the active caret [`TextCursor`] (`focus` + `affinity`).
    #[inline]
    #[must_use]
    pub(super) fn cursor(&self) -> TextCursor {
        TextCursor::new(self.selection.focus, self.affinity)
    }

    /// Returns the active [`ImePreedit`], if IME composition is in progress.
    #[inline]
    #[must_use]
    pub(super) fn preedit(&self) -> Option<&ImePreedit> {
        self.preedit.as_ref()
    }

    /// Returns `true` when an IME preedit composition string is active.
    #[inline]
    #[must_use]
    pub(super) fn is_composing(&self) -> bool {
        self.preedit.is_some()
    }

    /// Returns the currently selected UTF-8 slice (empty when selection is collapsed).
    #[inline]
    #[must_use]
    pub(super) fn selected_text(&self) -> &str {
        &self.text[self.selection.range()]
    }

    /// Synchronizes externally supplied text and optional selection into this buffer.
    ///
    /// Clears `preedit` only when the text actually changed, and resets `desired_x` and `affinity`
    /// whenever either text or selection actually changed. Returns `true` if either text or
    /// selection changed.
    pub(super) fn replace_external(
        &mut self,
        text: String,
        selection: Option<TextSelection>,
    ) -> bool {
        let text_changed = self.text != text;
        if text_changed {
            self.text = text;
            self.preedit = None;
        }
        let target_selection = match selection {
            Some(sel) => sel.clamped(&self.text),
            None => self.selection.clamped(&self.text),
        };
        let selection_changed = self.selection != target_selection;
        if selection_changed {
            self.selection = target_selection;
        }
        if text_changed || selection_changed {
            self.desired_x = None;
            self.affinity = TextAffinity::Downstream;
            true
        } else {
            false
        }
    }

    /// Sanitizes and inserts `raw` at the active selection, replacing any selected text.
    ///
    /// Filters control characters except `\t` and (when `multiline` is `true`) `\n`; strips `\r`
    /// and `\n` in single-line mode. Returns `true` only when `self.text` actually changed (e.g.,
    /// replacing `"a"` with `"a"` still collapses selection and clears `desired_x`, but returns
    /// `false` so callers do not fire spurious change notifications).
    pub(super) fn insert_text(&mut self, raw: &str, multiline: bool) -> bool {
        let sanitized = sanitize_inserted_text(raw, multiline);
        if sanitized.is_empty() {
            return false;
        }
        let range = self.selection.range();
        let start = range.start;
        let text_changed = &self.text[range.clone()] != sanitized.as_str();
        if text_changed {
            self.text.replace_range(range, &sanitized);
        }
        self.selection = TextSelection::collapsed(start + sanitized.len());
        self.affinity = TextAffinity::Downstream;
        self.desired_x = None;
        text_changed
    }

    /// Deletes the active selection, or one logical character/combining cluster (`\r\n` as one
    /// unit) before the caret when collapsed. Returns `true` if text changed.
    pub(super) fn backspace(&mut self) -> bool {
        self.desired_x = None;
        if !self.selection.is_collapsed() {
            return self.delete_active_selection();
        }
        let focus = self.selection.focus;
        if focus == 0 {
            return false;
        }
        let start = prev_cluster_boundary(&self.text, focus);
        self.delete_range(start..focus)
    }

    /// Deletes the active selection, or one logical character/combining cluster (`\r\n` as one
    /// unit) after the caret when collapsed. Returns `true` if text changed.
    pub(super) fn delete_forward(&mut self) -> bool {
        self.desired_x = None;
        if !self.selection.is_collapsed() {
            return self.delete_active_selection();
        }
        let focus = self.selection.focus;
        if focus >= self.text.len() {
            return false;
        }
        let end = next_cluster_boundary(&self.text, focus);
        self.delete_range(focus..end)
    }

    /// Deletes the active selection, or from the previous word boundary to the caret.
    /// Returns `true` if text changed.
    pub(super) fn delete_word_backward(&mut self) -> bool {
        self.desired_x = None;
        if !self.selection.is_collapsed() {
            return self.delete_active_selection();
        }
        let focus = self.selection.focus;
        if focus == 0 {
            return false;
        }
        let start = prev_word_boundary(&self.text, focus);
        self.delete_range(start..focus)
    }

    /// Deletes the active selection, or from the caret to the next word boundary.
    /// Returns `true` if text changed.
    pub(super) fn delete_word_forward(&mut self) -> bool {
        self.desired_x = None;
        if !self.selection.is_collapsed() {
            return self.delete_active_selection();
        }
        let focus = self.selection.focus;
        if focus >= self.text.len() {
            return false;
        }
        let end = next_word_boundary(&self.text, focus);
        self.delete_range(focus..end)
    }

    /// Removes and returns the selected text, or `None` when the selection is collapsed.
    pub(super) fn cut(&mut self) -> Option<String> {
        if self.selection.is_collapsed() {
            return None;
        }
        let range = self.selection.range();
        let start = range.start;
        let removed: String = self.text.drain(range).collect();
        self.selection = TextSelection::collapsed(start);
        self.affinity = TextAffinity::Downstream;
        self.desired_x = None;
        Some(removed)
    }

    /// Moves the caret to `cursor` (clamped to a valid UTF-8 boundary), optionally extending the
    /// selection from the existing anchor. Clears `desired_x` and returns `true` if selection or
    /// affinity changed.
    pub(super) fn set_cursor(&mut self, cursor: TextCursor, extend: bool) -> bool {
        self.desired_x = None;
        self.apply_cursor(cursor, extend)
    }

    /// Moves the caret one cluster left, or collapses a non-empty selection to its visually
    /// left-most endpoint when `extend` is `false`. Clears `desired_x` and returns `true` if
    /// selection or affinity changed.
    pub(super) fn move_left(&mut self, layout: Option<&TextLayout>, extend: bool) -> bool {
        self.desired_x = None;
        if !extend && !self.selection.is_collapsed() {
            let start = self.selection.start();
            let end = self.selection.end();
            let target = match layout {
                Some(layout) if !layout.is_empty() => {
                    let start_rect =
                        layout.caret_rect(TextCursor::new(start, TextAffinity::Downstream), 0.0);
                    let end_rect =
                        layout.caret_rect(TextCursor::new(end, TextAffinity::Downstream), 0.0);
                    if (start_rect.y - end_rect.y).abs() <= LINE_Y_EPSILON
                        && end_rect.x < start_rect.x
                    {
                        end
                    } else {
                        start
                    }
                }
                _ => start,
            };
            return self.apply_cursor(TextCursor::new(target, TextAffinity::Downstream), false);
        }
        let next = match layout {
            Some(layout) if !layout.is_empty() => layout.move_cursor_left(self.cursor()),
            _ => TextCursor::new(
                prev_cluster_boundary(&self.text, self.selection.focus),
                TextAffinity::Downstream,
            ),
        };
        self.apply_cursor(next, extend)
    }

    /// Moves the caret one cluster right, or collapses a non-empty selection to its visually
    /// right-most endpoint when `extend` is `false`. Clears `desired_x` and returns `true` if
    /// selection or affinity changed.
    pub(super) fn move_right(&mut self, layout: Option<&TextLayout>, extend: bool) -> bool {
        self.desired_x = None;
        if !extend && !self.selection.is_collapsed() {
            let start = self.selection.start();
            let end = self.selection.end();
            let target = match layout {
                Some(layout) if !layout.is_empty() => {
                    let start_rect =
                        layout.caret_rect(TextCursor::new(start, TextAffinity::Downstream), 0.0);
                    let end_rect =
                        layout.caret_rect(TextCursor::new(end, TextAffinity::Downstream), 0.0);
                    if (start_rect.y - end_rect.y).abs() <= LINE_Y_EPSILON
                        && start_rect.x > end_rect.x
                    {
                        start
                    } else {
                        end
                    }
                }
                _ => end,
            };
            return self.apply_cursor(TextCursor::new(target, TextAffinity::Downstream), false);
        }
        let next = match layout {
            Some(layout) if !layout.is_empty() => layout.move_cursor_right(self.cursor()),
            _ => TextCursor::new(
                next_cluster_boundary(&self.text, self.selection.focus),
                TextAffinity::Downstream,
            ),
        };
        self.apply_cursor(next, extend)
    }

    /// Moves the caret to the previous word boundary. Clears `desired_x` and returns `true` if
    /// selection or affinity changed.
    pub(super) fn move_word_left(&mut self, extend: bool) -> bool {
        self.desired_x = None;
        let target = prev_word_boundary(&self.text, self.selection.focus);
        self.apply_cursor(TextCursor::new(target, TextAffinity::Downstream), extend)
    }

    /// Moves the caret to the next word boundary. Clears `desired_x` and returns `true` if
    /// selection or affinity changed.
    pub(super) fn move_word_right(&mut self, extend: bool) -> bool {
        self.desired_x = None;
        let target = next_word_boundary(&self.text, self.selection.focus);
        self.apply_cursor(TextCursor::new(target, TextAffinity::Downstream), extend)
    }

    /// Moves the caret up one visual line while preserving `desired_x`.
    ///
    /// When already on the first visual line, moves to byte `0`. Returns `true` if selection or
    /// affinity changed.
    pub(super) fn move_up(&mut self, layout: &TextLayout, extend: bool) -> bool {
        if layout.is_empty() {
            return self.apply_cursor(TextCursor::new(0, TextAffinity::Downstream), extend);
        }
        let cur = self.cursor();
        let cur_rect = layout.caret_rect(cur, 0.0);
        let dx = *self.desired_x.get_or_insert(cur_rect.x);
        let moved = layout.move_cursor_up(cur);
        let moved_rect = layout.caret_rect(moved, 0.0);
        let target = if moved_rect.y < cur_rect.y - LINE_Y_EPSILON {
            layout.cursor_from_point([dx, moved_rect.y + moved_rect.height * 0.5])
        } else {
            TextCursor::new(0, TextAffinity::Downstream)
        };
        self.apply_cursor(target, extend)
    }

    /// Moves the caret down one visual line while preserving `desired_x`.
    ///
    /// When already on the last visual line, moves to `self.text.len()`. Returns `true` if
    /// selection or affinity changed.
    pub(super) fn move_down(&mut self, layout: &TextLayout, extend: bool) -> bool {
        if layout.is_empty() {
            return self.apply_cursor(
                TextCursor::new(self.text.len(), TextAffinity::Downstream),
                extend,
            );
        }
        let cur = self.cursor();
        let cur_rect = layout.caret_rect(cur, 0.0);
        let dx = *self.desired_x.get_or_insert(cur_rect.x);
        let moved = layout.move_cursor_down(cur);
        let moved_rect = layout.caret_rect(moved, 0.0);
        let target = if moved_rect.y > cur_rect.y + LINE_Y_EPSILON {
            layout.cursor_from_point([dx, moved_rect.y + moved_rect.height * 0.5])
        } else {
            TextCursor::new(self.text.len(), TextAffinity::Downstream)
        };
        self.apply_cursor(target, extend)
    }

    /// Moves the caret to the start of its current visual line. Clears `desired_x`.
    pub(super) fn move_line_start(&mut self, layout: &TextLayout, extend: bool) -> bool {
        self.desired_x = None;
        let next = if layout.is_empty() {
            let (start, _) = logical_line_bounds(&self.text, self.selection.focus);
            TextCursor::new(start, TextAffinity::Downstream)
        } else {
            layout.move_cursor_line_start(self.cursor())
        };
        self.apply_cursor(next, extend)
    }

    /// Moves the caret to the end of its current visual line. Clears `desired_x`.
    pub(super) fn move_line_end(&mut self, layout: &TextLayout, extend: bool) -> bool {
        self.desired_x = None;
        let next = if layout.is_empty() {
            let (_, end) = logical_line_bounds(&self.text, self.selection.focus);
            TextCursor::new(end, TextAffinity::Downstream)
        } else {
            layout.move_cursor_line_end(self.cursor())
        };
        self.apply_cursor(next, extend)
    }

    /// Moves the caret to byte `0` (start of document). Clears `desired_x`.
    pub(super) fn move_doc_start(&mut self, extend: bool) -> bool {
        self.desired_x = None;
        self.apply_cursor(TextCursor::new(0, TextAffinity::Downstream), extend)
    }

    /// Moves the caret to `self.text.len()` (end of document). Clears `desired_x`.
    pub(super) fn move_doc_end(&mut self, extend: bool) -> bool {
        self.desired_x = None;
        self.apply_cursor(
            TextCursor::new(self.text.len(), TextAffinity::Downstream),
            extend,
        )
    }

    /// Selects the entire document (`0..self.text.len()`). Clears `desired_x`.
    pub(super) fn select_all(&mut self) -> bool {
        self.desired_x = None;
        self.apply_selection(
            TextSelection::new(0, self.text.len()),
            TextAffinity::Downstream,
        )
    }

    /// Selects the word (or contiguous whitespace/punctuation run) around `byte_idx` using
    /// [`TextAffinity::Downstream`] for double-click selection. Clears `desired_x`.
    #[allow(dead_code)]
    pub(super) fn select_word_at(&mut self, byte_idx: usize) -> bool {
        self.select_word_at_cursor(TextCursor::new(byte_idx, TextAffinity::Downstream))
    }

    /// Selects the word (or contiguous whitespace/punctuation run) around `cursor`, honoring
    /// [`TextAffinity::Upstream`] by stepping back to the preceding scalar start when `index > 0`.
    /// Clears `desired_x`.
    pub(super) fn select_word_at_cursor(&mut self, cursor: TextCursor) -> bool {
        self.desired_x = None;
        if self.text.is_empty() {
            return self.apply_selection(TextSelection::collapsed(0), TextAffinity::Downstream);
        }
        let mut idx = floor_char_boundary(&self.text, cursor.index());
        if idx == self.text.len() || (cursor.affinity() == TextAffinity::Upstream && idx > 0) {
            idx = prev_char_boundary(&self.text, idx);
        }
        let Some(pivot) = self.text[idx..].chars().next() else {
            return self.apply_selection(TextSelection::collapsed(0), TextAffinity::Downstream);
        };
        let class = classify_select_char(pivot);

        // Expand backward across matching class.
        let mut start = idx;
        for (pos, ch) in self.text[..idx].char_indices().rev() {
            if classify_select_char(ch) == class {
                start = pos;
            } else {
                break;
            }
        }

        // Expand forward across matching class.
        let pivot_end = idx + pivot.len_utf8();
        let mut end = pivot_end;
        for (rel, ch) in self.text[pivot_end..].char_indices() {
            if classify_select_char(ch) == class {
                end = pivot_end + rel + ch.len_utf8();
            } else {
                break;
            }
        }

        self.apply_selection(TextSelection::new(start, end), TextAffinity::Downstream)
    }

    /// Selects the logical line containing `byte_idx` (excluding trailing `\r`/`\n`) for
    /// triple-click selection. Clears `desired_x`.
    pub(super) fn select_line_at(&mut self, byte_idx: usize) -> bool {
        self.desired_x = None;
        let (start, end) = logical_line_bounds(&self.text, byte_idx);
        self.apply_selection(TextSelection::new(start, end), TextAffinity::Downstream)
    }

    /// Updates or clears the active IME preedit composition string.
    ///
    /// An empty `text` clears `preedit` to `None`. Any provided `cursor` byte range is clamped to
    /// valid UTF-8 character boundaries inside `text` and ordered so `start <= end`.
    /// Returns `true` if `preedit` changed.
    pub(super) fn set_preedit(&mut self, text: String, cursor: Option<(usize, usize)>) -> bool {
        let next = if text.is_empty() {
            None
        } else {
            let clamped_cursor = cursor.map(|(a, b)| {
                let ca = floor_char_boundary(&text, a);
                let cb = floor_char_boundary(&text, b);
                (ca.min(cb), ca.max(cb))
            });
            Some(ImePreedit {
                text,
                cursor: clamped_cursor,
            })
        };
        if self.preedit == next {
            false
        } else {
            self.preedit = next;
            self.desired_x = None;
            true
        }
    }

    /// Finishes IME composition by clearing any active preedit and inserting `text` if non-empty.
    ///
    /// Returns `true` if committed buffer text changed.
    pub(super) fn commit_ime(&mut self, text: &str, multiline: bool) -> bool {
        self.preedit = None;
        if text.is_empty() {
            return false;
        }
        self.insert_text(text, multiline)
    }

    /// Clears any active IME preedit and returns `true` if one was present.
    pub(super) fn clear_preedit(&mut self) -> bool {
        self.preedit.take().is_some()
    }

    /// Synthesizes rich [`TextSpan`] segments embedding any active IME preedit inline at the
    /// active insertion point with underline enabled.
    ///
    /// Returns `None` when not composing so callers can use the faster plain-text shaping path.
    #[must_use]
    pub(super) fn display_spans(&self, _base_style: &TextStyle) -> Option<Vec<TextSpan>> {
        let preedit = self.preedit.as_ref()?;
        let range = self.selection.range();
        let prefix = &self.text[..range.start];
        let suffix = &self.text[range.end..];

        let mut spans = Vec::with_capacity(3);
        if !prefix.is_empty() {
            spans.push(TextSpan::new(prefix));
        }
        spans.push(TextSpan::new(preedit.text.as_str()).underline(true));
        if !suffix.is_empty() {
            spans.push(TextSpan::new(suffix));
        }
        Some(spans)
    }

    /// Returns `(full_preedit_range, optional_ime_subcursor_range)` in display-text byte offsets
    /// when composing, or `None` when no preedit is active.
    #[must_use]
    pub(super) fn preedit_display_ranges(&self) -> Option<(Range<usize>, Option<Range<usize>>)> {
        let preedit = self.preedit.as_ref()?;
        let base = self.selection.start();
        let full = base..(base + preedit.text.len());
        let sub = preedit.cursor.map(|(a, b)| (base + a)..(base + b));
        Some((full, sub))
    }

    /// Returns the caret [`TextCursor`] in display-text coordinates.
    ///
    /// When composing, places the caret at `preedit.cursor`'s end offset (or the end of the
    /// preedit string if no subcursor is set); otherwise returns [`Self::cursor`].
    #[must_use]
    pub(super) fn display_caret_cursor(&self) -> TextCursor {
        if let Some(preedit) = &self.preedit {
            let base = self.selection.start();
            let rel = preedit
                .cursor
                .map_or(preedit.text.len(), |(_, end)| end.min(preedit.text.len()));
            TextCursor::new(base + rel, TextAffinity::Downstream)
        } else {
            self.cursor()
        }
    }

    fn delete_active_selection(&mut self) -> bool {
        let range = self.selection.range();
        self.delete_range(range)
    }

    fn delete_range(&mut self, range: Range<usize>) -> bool {
        if range.start >= range.end {
            return false;
        }
        let start = range.start;
        self.text.drain(range);
        self.selection = TextSelection::collapsed(start);
        self.affinity = TextAffinity::Downstream;
        self.desired_x = None;
        true
    }

    fn apply_cursor(&mut self, cursor: TextCursor, extend: bool) -> bool {
        let idx = clamp_selection_boundary(&self.text, cursor.index());
        let next_selection = if extend {
            TextSelection::new(self.selection.anchor, idx)
        } else {
            TextSelection::collapsed(idx)
        };
        self.apply_selection(next_selection, cursor.affinity())
    }

    fn apply_selection(&mut self, selection: TextSelection, affinity: TextAffinity) -> bool {
        let changed = self.selection != selection || self.affinity != affinity;
        self.selection = selection;
        self.affinity = affinity;
        changed
    }
}

/// Filters control characters from inserted text, keeping `\t` and (when `multiline`) `\n`.
#[must_use]
fn sanitize_inserted_text(raw: &str, multiline: bool) -> String {
    raw.chars()
        .filter(|&c| {
            if multiline {
                !c.is_control() || c == '\t' || c == '\n'
            } else {
                !c.is_control() || c == '\t'
            }
        })
        .collect()
}

/// Returns `true` for Unicode combining marks, variation selectors, and emoji modifiers that
/// attach to a preceding base scalar value (UAX #29 `Extend` core subset).
#[inline]
#[must_use]
fn is_extending_mark(c: char) -> bool {
    matches!(
        c,
        '\u{0300}'..='\u{036F}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{3099}'..='\u{309A}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{FE20}'..='\u{FE2F}'
            | '\u{1F3FB}'..='\u{1F3FF}'
            | '\u{E0100}'..='\u{E01EF}'
    )
}

/// Steps back by one UTF-8 scalar value from `byte_idx`.
#[inline]
#[must_use]
fn prev_char_boundary(s: &str, byte_idx: usize) -> usize {
    let idx = floor_char_boundary(s, byte_idx);
    s[..idx].char_indices().next_back().map_or(0, |(pos, _)| pos)
}

/// Steps backward by one logical deletion/navigation unit, treating `\r\n` as a single unit and
/// backing up across any trailing combining marks to their base scalar value.
#[must_use]
fn prev_cluster_boundary(s: &str, byte_idx: usize) -> usize {
    let idx = floor_char_boundary(s, byte_idx);
    if idx == 0 {
        return 0;
    }
    if s[..idx].ends_with("\r\n") {
        return idx - 2;
    }
    for (pos, ch) in s[..idx].char_indices().rev() {
        if !is_extending_mark(ch) {
            return pos;
        }
    }
    0
}

/// Steps forward by one logical deletion/navigation unit, treating `\r\n` as a single unit and
/// including any immediately following combining marks.
#[must_use]
fn next_cluster_boundary(s: &str, byte_idx: usize) -> usize {
    let idx = floor_char_boundary(s, byte_idx);
    if idx >= s.len() {
        return s.len();
    }
    if s[idx..].starts_with("\r\n") {
        return idx + 2;
    }
    let mut iter = s[idx..].char_indices();
    let Some((_, first)) = iter.next() else {
        return s.len();
    };
    let mut end = idx + first.len_utf8();
    for (rel, ch) in iter {
        if is_extending_mark(ch) {
            end = idx + rel + ch.len_utf8();
        } else {
            break;
        }
    }
    end
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WordClass {
    Whitespace,
    Word,
    Punctuation,
}

#[inline]
#[must_use]
fn classify_word_char(c: char) -> WordClass {
    if c.is_whitespace() {
        WordClass::Whitespace
    } else if c.is_alphanumeric() || c == '_' || is_extending_mark(c) {
        WordClass::Word
    } else {
        WordClass::Punctuation
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SelectClass {
    Newline,
    HorizontalSpace,
    Word,
    Punctuation,
}

#[inline]
#[must_use]
fn classify_select_char(c: char) -> SelectClass {
    if matches!(c, '\n' | '\r') {
        SelectClass::Newline
    } else if c.is_whitespace() {
        SelectClass::HorizontalSpace
    } else if c.is_alphanumeric() || c == '_' || is_extending_mark(c) {
        SelectClass::Word
    } else {
        SelectClass::Punctuation
    }
}

/// Finds the start of the previous word/punctuation token before `byte_idx` (skipping preceding
/// whitespace first).
#[must_use]
fn prev_word_boundary(s: &str, byte_idx: usize) -> usize {
    let idx = floor_char_boundary(s, byte_idx);
    if idx == 0 {
        return 0;
    }
    let mut iter = s[..idx].char_indices().rev().peekable();
    let mut pos = idx;
    while let Some(&(i, c)) = iter.peek() {
        if classify_word_char(c) == WordClass::Whitespace {
            pos = i;
            iter.next();
        } else {
            break;
        }
    }
    if let Some(&(first_i, first_c)) = iter.peek() {
        let target = classify_word_char(first_c);
        pos = first_i;
        iter.next();
        while let Some(&(i, c)) = iter.peek() {
            if classify_word_char(c) == target {
                pos = i;
                iter.next();
            } else {
                break;
            }
        }
    }
    pos
}

/// Finds the end of the next word/punctuation token after `byte_idx` (skipping leading whitespace
/// first).
#[must_use]
fn next_word_boundary(s: &str, byte_idx: usize) -> usize {
    let idx = floor_char_boundary(s, byte_idx);
    if idx >= s.len() {
        return s.len();
    }
    let mut iter = s[idx..].char_indices().peekable();
    let mut rel_end = 0usize;
    while let Some(&(i, c)) = iter.peek() {
        if classify_word_char(c) == WordClass::Whitespace {
            rel_end = i + c.len_utf8();
            iter.next();
        } else {
            break;
        }
    }
    if let Some(&(first_i, first_c)) = iter.peek() {
        let target = classify_word_char(first_c);
        rel_end = first_i + first_c.len_utf8();
        iter.next();
        while let Some(&(i, c)) = iter.peek() {
            if classify_word_char(c) == target {
                rel_end = i + c.len_utf8();
                iter.next();
            } else {
                break;
            }
        }
    }
    idx + rel_end
}

/// Computes `(start, end)` byte offsets of the logical line containing `byte_idx`, excluding any
/// trailing `\r\n` or `\n` terminator.
#[must_use]
fn logical_line_bounds(s: &str, byte_idx: usize) -> (usize, usize) {
    if s.is_empty() {
        return (0, 0);
    }
    let idx = floor_char_boundary(s, byte_idx);
    let start = s[..idx].rfind('\n').map_or(0, |pos| pos + 1);
    let raw_end = s[idx..].find('\n').map_or(s.len(), |rel| idx + rel);
    let end = if raw_end > start && s.as_bytes()[raw_end - 1] == b'\r' {
        raw_end - 1
    } else {
        raw_end
    };
    (start, end)
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use crate::model::{GenericFamily, TextAlign, TextEngine};

    use super::*;

    fn engine_with_font() -> TextEngine {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../matcha-web/src/assets/NotoSansJP-VF.ttf");
        if let Ok(bytes) = std::fs::read(&path) {
            let engine = TextEngine::empty();
            let faces = engine.register_font_bytes(Arc::<[u8]>::from(bytes));
            assert!(faces >= 1);
            assert!(engine.set_generic_family(GenericFamily::SansSerif, "Noto Sans JP"));
            engine
        } else {
            TextEngine::new()
        }
    }

    fn build_layout(engine: &TextEngine, text: &str, max_width: Option<f32>) -> TextLayout {
        let style = TextStyle::new().font_size(16.0);
        let mut layout = engine.shape_plain(text, &style);
        layout.break_lines(max_width, TextAlign::Start, None);
        layout
    }

    #[test]
    fn constructors_accessors_and_external_sync() {
        let buf = TextEditBuffer::new("hello".to_owned());
        assert_eq!(buf.text(), "hello");
        assert_eq!(buf.selection(), TextSelection::collapsed(5));
        assert_eq!(buf.affinity(), TextAffinity::Downstream);
        assert_eq!(buf.cursor(), TextCursor::new(5, TextAffinity::Downstream));
        assert!(buf.preedit().is_none());
        assert!(!buf.is_composing());
        assert_eq!(buf.selected_text(), "");

        // with_selection clamps mid-UTF-8 offsets.
        let mut buf = TextEditBuffer::with_selection("あいう".to_owned(), TextSelection::new(1, 5));
        assert_eq!(buf.selection(), TextSelection::new(0, 3));
        assert_eq!(buf.selected_text(), "あ");

        // replace_external with identical text & None selection is a no-op and preserves preedit.
        assert!(buf.set_preedit("ん".to_owned(), Some((0, 3))));
        assert!(!buf.replace_external("あいう".to_owned(), None));
        assert!(buf.is_composing());

        // replace_external with same text and new selection updates selection without clearing preedit.
        assert!(buf.replace_external("あいう".to_owned(), Some(TextSelection::new(3, 9))));
        assert_eq!(buf.selection(), TextSelection::new(3, 9));
        assert!(buf.is_composing());

        // replace_external with new text clears preedit and clamps selection.
        assert!(buf.replace_external("え".to_owned(), None));
        assert_eq!(buf.text(), "え");
        assert_eq!(buf.selection(), TextSelection::new(3, 3));
        assert!(!buf.is_composing());
    }

    #[test]
    fn insert_text_sanitizes_controls_and_handles_single_vs_multiline() {
        let mut buf = TextEditBuffer::new(String::new());

        // Single-line strips \r, \n, and control chars, but preserves \t.
        assert!(buf.insert_text("a\x00\x1bb\r\nc\td", false));
        assert_eq!(buf.text(), "abc\td");
        assert_eq!(buf.selection(), TextSelection::collapsed("abc\td".len()));

        // Control-only input in single-line mode is a no-op and preserves active selection.
        assert!(buf.select_all());
        assert!(!buf.insert_text("\r\n\x00\x07", false));
        assert_eq!(buf.text(), "abc\td");
        assert_eq!(buf.selected_text(), "abc\td");

        // Multiline preserves \n and \t while stripping \r and other control chars.
        assert!(buf.insert_text("line1\r\nline2\t\x1bend", true));
        assert_eq!(buf.text(), "line1\nline2\tend");
        assert_eq!(buf.selection(), TextSelection::collapsed(buf.text().len()));
    }

    #[test]
    fn backspace_delete_forward_crlf_combining_marks_and_cut() {
        // CRLF deleted as a single logical unit in both directions.
        let mut buf = TextEditBuffer::with_selection(
            "a\r\nb".to_owned(),
            TextSelection::collapsed(3),
        );
        assert!(buf.backspace());
        assert_eq!(buf.text(), "ab");
        assert_eq!(buf.selection(), TextSelection::collapsed(1));

        let mut buf = TextEditBuffer::with_selection(
            "a\r\nb".to_owned(),
            TextSelection::collapsed(1),
        );
        assert!(buf.delete_forward());
        assert_eq!(buf.text(), "ab");
        assert_eq!(buf.selection(), TextSelection::collapsed(1));

        // Combining marks (NFD 'é' = 'e' + U+0301, NFD 'が' = 'か' + U+3099) delete cleanly as clusters.
        let nfd = "e\u{0301}か\u{3099}x".to_owned();
        let mut buf = TextEditBuffer::new(nfd);
        assert!(buf.backspace()); // removes 'x'
        assert_eq!(buf.text(), "e\u{0301}か\u{3099}");
        assert!(buf.backspace()); // removes 'か' + U+3099
        assert_eq!(buf.text(), "e\u{0301}");
        assert!(buf.backspace()); // removes 'e' + U+0301
        assert_eq!(buf.text(), "");
        assert!(!buf.backspace()); // empty -> false

        // delete_forward across combining mark cluster does not leave orphan mark.
        let mut buf = TextEditBuffer::with_selection(
            "e\u{0301}z".to_owned(),
            TextSelection::collapsed(0),
        );
        assert!(buf.delete_forward());
        assert_eq!(buf.text(), "z");
        assert!(buf.delete_forward());
        assert_eq!(buf.text(), "");
        assert!(!buf.delete_forward());

        // Selection deletion and cut().
        let mut buf = TextEditBuffer::with_selection(
            "hello world".to_owned(),
            TextSelection::new(11, 6),
        );
        assert_eq!(buf.cut(), Some("world".to_owned()));
        assert_eq!(buf.text(), "hello ");
        assert_eq!(buf.selection(), TextSelection::collapsed(6));
        assert_eq!(buf.cut(), None);
    }

    #[test]
    fn word_navigation_and_word_deletion() {
        let mut buf = TextEditBuffer::with_selection(
            "hello   foo_bar::baz 日本語".to_owned(),
            TextSelection::collapsed(0),
        );

        assert!(buf.move_word_right(false));
        assert_eq!(buf.selection().focus, 5); // "hello|"

        assert!(buf.move_word_right(false));
        assert_eq!(buf.selection().focus, 15); // "hello   foo_bar|"

        assert!(buf.move_word_right(false));
        assert_eq!(buf.selection().focus, 17); // "hello   foo_bar::|"

        assert!(buf.move_word_right(true));
        assert_eq!(buf.selected_text(), "baz");

        assert!(buf.move_word_right(false));
        assert_eq!(buf.selection().focus, buf.text().len());

        // Moving left by word lands at token starts.
        assert!(buf.move_word_left(false));
        assert_eq!(&buf.text()[buf.selection().focus..], "日本語");

        assert!(buf.move_word_left(false));
        assert_eq!(&buf.text()[buf.selection().focus..], "baz 日本語");

        // Word deletion backward and forward.
        let mut del = TextEditBuffer::new("alpha beta gamma".to_owned());
        assert!(del.delete_word_backward());
        assert_eq!(del.text(), "alpha beta ");
        assert!(del.delete_word_backward());
        assert_eq!(del.text(), "alpha ");

        assert!(del.move_doc_start(false));
        assert!(del.delete_word_forward());
        assert_eq!(del.text(), " ");
        assert!(del.delete_word_forward());
        assert_eq!(del.text(), "");
        assert!(!del.delete_word_forward());
    }

    #[test]
    fn horizontal_navigation_collapses_selection_and_uses_layout() {
        let engine = engine_with_font();
        let text = "Hello 日本";
        let layout = build_layout(&engine, text, None);

        let mut buf = TextEditBuffer::with_selection(text.to_owned(), TextSelection::new(2, 6));
        // Unextended move_left collapses to start (2).
        assert!(buf.move_left(Some(&layout), false));
        assert_eq!(buf.selection(), TextSelection::collapsed(2));

        // Extend right across 'l', 'l', 'o', ' ', '日'.
        for _ in 0..5 {
            assert!(buf.move_right(Some(&layout), true));
        }
        assert_eq!(buf.selected_text(), "llo 日");

        // Unextended move_right collapses to end of selection.
        let expected_end = buf.selection().end();
        assert!(buf.move_right(Some(&layout), false));
        assert_eq!(buf.selection(), TextSelection::collapsed(expected_end));

        // Logical fallback when layout is None handles multi-byte UTF-8 safely.
        assert!(buf.move_right(None, false));
        assert_eq!(buf.selection().focus, text.len());
        assert!(!buf.move_right(None, false));
        assert!(buf.move_left(None, false));
        assert_eq!(&buf.text()[buf.selection().focus..], "本");
    }

    #[test]
    fn vertical_navigation_preserves_desired_x_and_clamps_first_and_last_lines() {
        let engine = engine_with_font();
        let text = "Hello world!\n\nHello world!";
        let layout = build_layout(&engine, text, None);
        assert_eq!(layout.line_count(), 3);

        // Start near the end of line 0 ("Hello world|!").
        let start_col = "Hello world".len();
        let mut buf =
            TextEditBuffer::with_selection(text.to_owned(), TextSelection::collapsed(start_col));

        // Move down onto the empty middle line -> lands at byte 13 ("\n|").
        assert!(buf.move_down(&layout, false));
        assert_eq!(buf.selection().focus, "Hello world!\n".len());

        // Move down again onto line 2 -> desired_x restores near the end of line 2!
        assert!(buf.move_down(&layout, false));
        let line2_start = "Hello world!\n\n".len();
        assert!(
            buf.selection().focus >= line2_start + 8,
            "expected desired_x to restore near end of line 2, got focus={} (line2_start={})",
            buf.selection().focus,
            line2_start
        );

        // Move down on the last line -> clamps to end of document.
        assert!(buf.move_down(&layout, false));
        assert_eq!(buf.selection().focus, text.len());
        assert!(!buf.move_down(&layout, false));

        // Move up back across empty line to line 0.
        assert!(buf.move_up(&layout, false));
        assert_eq!(buf.selection().focus, "Hello world!\n".len());
        assert!(buf.move_up(&layout, false));
        assert!(buf.selection().focus > 8 && buf.selection().focus <= "Hello world!".len());

        // Move up on the first line -> clamps to byte 0.
        assert!(buf.move_up(&layout, false));
        assert_eq!(buf.selection().focus, 0);
        assert!(!buf.move_up(&layout, false));

        // Horizontal movement clears desired_x.
        assert!(buf.move_right(Some(&layout), false));
        assert!(buf.desired_x.is_none());
    }

    #[test]
    fn line_start_end_doc_start_end_and_click_selections() {
        let engine = engine_with_font();
        let text = "first line\r\nsecond line\nthird";
        let layout = build_layout(&engine, text, None);

        let mut buf = TextEditBuffer::with_selection(text.to_owned(), TextSelection::collapsed(15));
        assert!(buf.move_line_start(&layout, false));
        assert_eq!(buf.selection().focus, "first line\r\n".len());

        assert!(buf.move_line_end(&layout, true));
        assert_eq!(buf.selected_text(), "second line");

        assert!(buf.move_doc_start(false));
        assert_eq!(buf.selection(), TextSelection::collapsed(0));

        assert!(buf.move_doc_end(true));
        assert_eq!(buf.selected_text(), text);

        // Double-click word selection (including past-end and mid-UTF-8 safety).
        let mut word_buf = TextEditBuffer::new("hello   日本語!".to_owned());
        assert!(word_buf.select_word_at(2));
        assert_eq!(word_buf.selected_text(), "hello");
        assert!(word_buf.select_word_at(6));
        assert_eq!(word_buf.selected_text(), "   ");
        assert!(word_buf.select_word_at(9)); // mid-char inside '日'
        assert_eq!(word_buf.selected_text(), "日本語");
        assert!(word_buf.select_word_at(999)); // clamped past end -> '!'
        assert_eq!(word_buf.selected_text(), "!");

        // Triple-click line selection handles LF and CRLF without including terminators.
        assert!(buf.select_line_at(3));
        assert_eq!(buf.selected_text(), "first line");
        assert!(!buf.select_line_at(11)); // same line via '\n' of "\r\n" -> no-op
        assert_eq!(buf.selected_text(), "first line");
        assert!(buf.select_line_at(12)); // start of line 2
        assert_eq!(buf.selected_text(), "second line");
        assert!(buf.select_line_at(11)); // from line 2 back to '\n' of "\r\n" selects line 1
        assert_eq!(buf.selected_text(), "first line");
        assert!(buf.select_line_at(999)); // end of doc
        assert_eq!(buf.selected_text(), "third");
    }

    #[test]
    fn ime_preedit_display_spans_ranges_caret_and_commit() {
        let base_style = TextStyle::new().font_size(16.0);
        let mut buf = TextEditBuffer::with_selection(
            "Hello world".to_owned(),
            TextSelection::new(6, 11), // "world" selected
        );

        // Not composing -> display_spans is None, preedit_display_ranges is None, caret matches buffer cursor.
        assert!(buf.display_spans(&base_style).is_none());
        assert!(buf.preedit_display_ranges().is_none());
        assert_eq!(buf.display_caret_cursor(), buf.cursor());

        // Set preedit with mid-UTF-8 inverted cursor tuple -> clamped and ordered cleanly.
        // "にほん" = 9 bytes ('に' 0..3, 'ほ' 3..6, 'ん' 6..9).
        assert!(buf.set_preedit("にほん".to_owned(), Some((7, 2))));
        assert!(buf.is_composing());
        assert_eq!(
            buf.preedit(),
            Some(&ImePreedit {
                text: "にほん".to_owned(),
                cursor: Some((0, 6)),
            })
        );

        // Display spans embed preedit underlined at selection.start(), replacing selected "world".
        let spans = buf
            .display_spans(&base_style)
            .expect("composing buffer must return display spans");
        assert_eq!(spans.len(), 2); // prefix "Hello " + preedit "にほん" (suffix is empty)
        assert_eq!(spans[0].text(), "Hello ");
        assert_eq!(spans[0].has_underline(), None);
        assert_eq!(spans[1].text(), "にほん");
        assert_eq!(spans[1].has_underline(), Some(true));

        // Preedit ranges and caret mapped into display string starting at byte 6.
        assert_eq!(buf.preedit_display_ranges(), Some((6..15, Some(6..12))));
        assert_eq!(
            buf.display_caret_cursor(),
            TextCursor::new(12, TextAffinity::Downstream)
        );

        // Mid-string composition produces 3 spans: prefix, underlined preedit, suffix.
        let mut mid = TextEditBuffer::with_selection("AB".to_owned(), TextSelection::collapsed(1));
        assert!(mid.set_preedit("あ".to_owned(), None));
        let mid_spans = mid
            .display_spans(&base_style)
            .expect("composing buffer must return display spans");
        assert_eq!(mid_spans.len(), 3);
        assert_eq!(mid_spans[0].text(), "A");
        assert_eq!(mid_spans[1].text(), "あ");
        assert_eq!(mid_spans[1].has_underline(), Some(true));
        assert_eq!(mid_spans[2].text(), "B");
        assert_eq!(mid.preedit_display_ranges(), Some((1..4, None)));
        assert_eq!(
            mid.display_caret_cursor(),
            TextCursor::new(4, TextAffinity::Downstream)
        );

        // Empty set_preedit clears composition.
        assert!(mid.set_preedit(String::new(), None));
        assert!(!mid.is_composing());
        assert!(!mid.clear_preedit());

        // commit_ime clears preedit and inserts committed text replacing the active selection.
        assert!(buf.commit_ime("日本", false));
        assert!(!buf.is_composing());
        assert_eq!(buf.text(), "Hello 日本");
        assert_eq!(buf.selection(), TextSelection::collapsed("Hello 日本".len()));

        // Empty commit_ime clears preedit without changing text.
        assert!(buf.set_preedit("てすと".to_owned(), None));
        assert!(!buf.commit_ime("", false));
        assert!(!buf.is_composing());
        assert_eq!(buf.text(), "Hello 日本");
    }

    #[test]
    fn insert_text_same_content_collapses_selection_without_reporting_text_change() {
        let mut buf = TextEditBuffer::with_selection("abc".to_owned(), TextSelection::new(0, 1));
        buf.desired_x = Some(42.0);
        buf.affinity = TextAffinity::Upstream;

        // Replacing "a" with "a" leaves text identical -> returns false, but collapses selection
        // and clears desired_x / affinity.
        assert!(!buf.insert_text("a", false));
        assert_eq!(buf.text(), "abc");
        assert_eq!(buf.selection(), TextSelection::collapsed(1));
        assert!(buf.desired_x.is_none());
        assert_eq!(buf.affinity(), TextAffinity::Downstream);
    }

    #[test]
    fn replace_external_selection_only_resets_desired_x_and_affinity() {
        let mut buf = TextEditBuffer::new("hello".to_owned());
        buf.desired_x = Some(80.0);
        buf.affinity = TextAffinity::Upstream;

        // Identical echo preserves desired_x and affinity.
        assert!(!buf.replace_external("hello".to_owned(), Some(TextSelection::collapsed(5))));
        assert_eq!(buf.desired_x, Some(80.0));
        assert_eq!(buf.affinity(), TextAffinity::Upstream);

        // External selection change resets desired_x and affinity even when text is unchanged.
        assert!(buf.replace_external("hello".to_owned(), Some(TextSelection::collapsed(2))));
        assert_eq!(buf.selection(), TextSelection::collapsed(2));
        assert!(buf.desired_x.is_none());
        assert_eq!(buf.affinity(), TextAffinity::Downstream);
    }

    #[test]
    fn select_word_at_cursor_respects_upstream_affinity() {
        let mut buf = TextEditBuffer::new("hello world".to_owned());
        // Byte 5 is the space after 'o'. Upstream affinity indicates the right half of 'o'.
        assert!(buf.select_word_at_cursor(TextCursor::new(5, TextAffinity::Upstream)));
        assert_eq!(buf.selected_text(), "hello");

        // Downstream affinity at byte 5 targets the space itself.
        assert!(buf.select_word_at_cursor(TextCursor::new(5, TextAffinity::Downstream)));
        assert_eq!(buf.selected_text(), " ");

        // Upstream at byte 0 stays at byte 0 and selects "hello".
        assert!(buf.select_word_at_cursor(TextCursor::new(0, TextAffinity::Upstream)));
        assert_eq!(buf.selected_text(), "hello");
    }

    #[test]
    fn rtl_selection_collapse_uses_visual_edges() {
        let engine = TextEngine::new();
        let rtl = "שלום";
        let layout = build_layout(&engine, rtl, None);
        let start_x = layout
            .caret_rect(TextCursor::new(0, TextAffinity::Downstream), 0.0)
            .x;
        let end_x = layout
            .caret_rect(TextCursor::new(rtl.len(), TextAffinity::Downstream), 0.0)
            .x;
        if end_x < start_x {
            let mut left_buf =
                TextEditBuffer::with_selection(rtl.to_owned(), TextSelection::new(0, rtl.len()));
            assert!(left_buf.move_left(Some(&layout), false));
            assert_eq!(left_buf.selection(), TextSelection::collapsed(rtl.len()));

            let mut right_buf =
                TextEditBuffer::with_selection(rtl.to_owned(), TextSelection::new(0, rtl.len()));
            assert!(right_buf.move_right(Some(&layout), false));
            assert_eq!(right_buf.selection(), TextSelection::collapsed(0));
        }
    }
}
