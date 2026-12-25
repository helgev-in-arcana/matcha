//! Section 4 of the showcase: comprehensive interactive coverage of [`TextInput`],
//! [`TextState`], and [`TextSelection`] in `matcha_better_tree_widgets::function`.

use std::collections::VecDeque;

use matcha_better_tree::app::model::ModelContext;
use matcha_better_tree::component::{Component, EventSender};
use matcha_better_tree::widget::{FocusReason, View};
use matcha_better_tree_widgets::prelude::*;

use crate::theme;

const MAX_LOG_ENTRIES: usize = 5;
const LOG_PREVIEW_CHARS: usize = 56;

const UNCONTROLLED_INITIAL: &str = "Edit freely & press Enter to submit (Init mode)";
const CONTROLLED_INITIAL: &str = "Controlled echo preserves caret & selection";
const CONTROLLED_PRESET: &str = "Matcha Controlled Preset 2026";
const SHARED_INITIAL: &str = "Shared SSoT buffer — edit or mutate via buttons";

const EDITOR_INITIAL: &str = concat!(
    "Matcha Multiline TextInput — Parley shaping + Swash rasterizer\n",
    "日本語IME入力・変換候補・絵文字テスト 🍵✨\n",
    "Try Ctrl+Arrows for word jumps, Shift+Arrows to select, and Up/Down to preserve desired_x.\n",
    "Double-click selects a word; triple-click selects an entire line.",
);

const LONG_UNBROKEN_TOKEN: &str = "\nhorizontal_caret_scroll_probe_0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz_end";

const NEWLINE_BLOCK: &str = concat!(
    "\n--- Inserted Block ---\n",
    "日本語とEnglishが混在する複数行テキスト。\n",
    "Vertical scroll & desired_x caret preservation check.",
);

#[derive(Debug, Clone)]
pub enum TextInputMsg {
    // Card 1: Value-sync modes
    UncontrolledChanged(String),
    UncontrolledSubmitted(String),
    UncontrolledFocus(FocusChange),

    ControlledChanged(String),
    ControlledSubmitted(String),
    ControlledFocus(FocusChange),
    ToggleUppercase,
    SetControlledPreset,
    ClearControlled,

    SharedChanged(String),
    SharedSubmitted(String),
    SharedFocus(FocusChange),
    SharedInsertJpEmoji,
    SharedSelectAll,
    SharedCollapseEnd,
    SharedClear,

    // Card 2: Multiline editor
    EditorChanged(String),
    EditorSubmitted(String),
    EditorFocus(FocusChange),
    ToggleEditorMultiline,
    CycleEditorAlign,
    ToggleEditorMonospace,
    EditorInsertLongToken,
    EditorInsertNewlineBlock,
    EditorClear,

    // Card 3: States & styling gallery
    PlaceholderChanged(String),
    PlaceholderSubmitted(String),
    PlaceholderFocus(FocusChange),

    StyledChanged(String),
    StyledSubmitted(String),
    StyledFocus(FocusChange),

    ReadOnlyFocus(FocusChange),

    ClearLog,
}

/// Section 4 showcase component demonstrating every `TextInput`, `TextState`, and
/// `TextSelection` capability.
pub struct TextInputSection {
    // Card 1: 3 Value-Sync Modes
    uncontrolled_focus: Option<FocusChange>,
    uncontrolled_submit_count: usize,
    uncontrolled_last_submit: String,

    controlled_value: String,
    controlled_uppercase: bool,
    controlled_focus: Option<FocusChange>,

    shared_state: TextState,
    shared_focus: Option<FocusChange>,

    // Card 2: Multiline Editor
    editor_state: TextState,
    editor_multiline: bool,
    editor_align: TextAlign,
    editor_monospace: bool,
    editor_focus: Option<FocusChange>,

    // Card 3: States & Styling Gallery
    placeholder_focus: Option<FocusChange>,
    styled_focus: Option<FocusChange>,
    read_only_focus: Option<FocusChange>,

    // Shared Event Log
    event_seq: usize,
    change_count: usize,
    submit_count: usize,
    last_change: String,
    last_submit: String,
    recent_events: VecDeque<String>,
}

impl Default for TextInputSection {
    fn default() -> Self {
        Self {
            uncontrolled_focus: None,
            uncontrolled_submit_count: 0,
            uncontrolled_last_submit: String::from("(none yet — press Enter in the Init field)"),

            controlled_value: String::from(CONTROLLED_INITIAL),
            controlled_uppercase: false,
            controlled_focus: None,

            shared_state: TextState::with_text(SHARED_INITIAL),
            shared_focus: None,

            editor_state: TextState::with_text(EDITOR_INITIAL),
            editor_multiline: true,
            editor_align: TextAlign::Start,
            editor_monospace: false,
            editor_focus: None,

            placeholder_focus: None,
            styled_focus: None,
            read_only_focus: None,

            event_seq: 0,
            change_count: 0,
            submit_count: 0,
            last_change: String::from("(none)"),
            last_submit: String::from("(none)"),
            recent_events: VecDeque::with_capacity(MAX_LOG_ENTRIES),
        }
    }
}

impl TextInputSection {
    fn record_change(&mut self, source: &str, value: &str) {
        self.change_count += 1;
        let preview = preview_text(value, LOG_PREVIEW_CHARS);
        self.last_change = format!("[{source}] \"{preview}\"");
        self.push_log(format!("on_change  [{source}] \"{preview}\""));
    }

    fn record_submit(&mut self, source: &str, value: &str) {
        self.submit_count += 1;
        let preview = preview_text(value, LOG_PREVIEW_CHARS);
        self.last_submit = format!("[{source}] \"{preview}\"");
        self.push_log(format!("on_submit  [{source}] \"{preview}\""));
    }

    fn record_action(&mut self, source: &str, detail: &str) {
        self.push_log(format!("mutation   [{source}] {detail}"));
    }

    fn push_log(&mut self, entry: String) {
        self.event_seq += 1;
        if self.recent_events.len() == MAX_LOG_ENTRIES {
            let _ = self.recent_events.pop_front();
        }
        self.recent_events
            .push_back(format!("#{:03} {entry}", self.event_seq));
    }

    fn build_sync_modes_card(&self, events: &EventSender<TextInputMsg>) -> impl View {
        // --- 1A. Uncontrolled (Init) ---
        let uncontrolled_input = TextInput::new(UNCONTROLLED_INITIAL)
            .placeholder("Type here and press Enter to fire on_submit...")
            .placeholder_color(theme::TEXT_MUTED)
            .style(theme::body_style())
            .caret_color(theme::ACCENT)
            .selection_color(theme::ACCENT.with_alpha(0.35))
            .on_change(events.map(TextInputMsg::UncontrolledChanged))
            .on_submit(events.map(TextInputMsg::UncontrolledSubmitted))
            .on_focus_change(events.map(TextInputMsg::UncontrolledFocus))
            .label("showcase_text_init");

        let uncontrolled_block = column()
            .gap(6.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(
                        row()
                            .gap(8.0)
                            .cross_align(CrossAlign::Center)
                            .child(theme::badge("Init", theme::INFO))
                            .child(
                                Text::new("Uncontrolled (TextInput::new)")
                                    .style(theme::subtitle_style()),
                            ),
                    )
                    .child(theme::badge(
                        focus_status_label(self.uncontrolled_focus),
                        focus_badge_color(self.uncontrolled_focus),
                    )),
            )
            .child(input_frame(uncontrolled_input, self.uncontrolled_focus, false))
            .child(
                Text::new(format!(
                    "Submits: {} | Last submit: {}",
                    self.uncontrolled_submit_count, self.uncontrolled_last_submit
                ))
                .style(theme::mono_style())
                .color(theme::TEXT_SECONDARY),
            )
            .padding_xy(12.0, 10.0)
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_SURFACE)
                    .border(Border::new(1.0, theme::BORDER_SUBTLE)),
            );

        // --- 1B. Controlled (Always) ---
        let controlled_input = TextInput::new("")
            .value(self.controlled_value.as_str())
            .placeholder("Controlled value synced every view()...")
            .placeholder_color(theme::TEXT_MUTED)
            .style(theme::body_style())
            .caret_color(theme::PURPLE)
            .selection_color(theme::PURPLE.with_alpha(0.35))
            .on_change(events.map(TextInputMsg::ControlledChanged))
            .on_submit(events.map(TextInputMsg::ControlledSubmitted))
            .on_focus_change(events.map(TextInputMsg::ControlledFocus))
            .label("showcase_text_always");

        let controlled_block = column()
            .gap(6.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(
                        row()
                            .gap(8.0)
                            .cross_align(CrossAlign::Center)
                            .child(theme::badge("Always", theme::PURPLE))
                            .child(
                                Text::new("Controlled (TextInput::value)")
                                    .style(theme::subtitle_style()),
                            ),
                    )
                    .child(theme::badge(
                        focus_status_label(self.controlled_focus),
                        focus_badge_color(self.controlled_focus),
                    )),
            )
            .child(input_frame(controlled_input, self.controlled_focus, false))
            .child(
                row()
                    .gap(8.0)
                    .cross_align(CrossAlign::Center)
                    .child(theme::pill_button(
                        if self.controlled_uppercase {
                            "Force Uppercase: ON"
                        } else {
                            "Force Uppercase: OFF"
                        },
                        self.controlled_uppercase,
                        events.emit_any(TextInputMsg::ToggleUppercase),
                    ))
                    .child(theme::pill_button(
                        "Set Preset",
                        false,
                        events.emit_any(TextInputMsg::SetControlledPreset),
                    ))
                    .child(theme::pill_button(
                        "Clear",
                        false,
                        events.emit_any(TextInputMsg::ClearControlled),
                    )),
            )
            .child(
                Text::new(format!(
                    "Component state ({} bytes, {} chars): matching echo preserves caret & selection.",
                    self.controlled_value.len(),
                    self.controlled_value.chars().count()
                ))
                .style(theme::caption_style()),
            )
            .padding_xy(12.0, 10.0)
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_SURFACE)
                    .border(Border::new(1.0, theme::BORDER_SUBTLE)),
            );

        // --- 1C. Shared SSoT (Shared via TextState) ---
        let shared_bytes = self.shared_state.len();
        let shared_empty = self.shared_state.is_empty();
        let shared_chars = self.shared_state.with_str(|s| s.chars().count());
        let shared_sel = self.shared_state.selection();
        let shared_range = shared_sel.range();
        let shared_sel_kind = if shared_sel.is_collapsed() {
            "collapsed"
        } else {
            "range"
        };

        let shared_input = TextInput::with_state(self.shared_state.clone())
            .placeholder("Shared TextState buffer (empty)...")
            .placeholder_color(theme::TEXT_MUTED)
            .style(theme::body_style())
            .caret_color(theme::SUCCESS)
            .selection_color(theme::SUCCESS.with_alpha(0.32))
            .on_change(events.map(TextInputMsg::SharedChanged))
            .on_submit(events.map(TextInputMsg::SharedSubmitted))
            .on_focus_change(events.map(TextInputMsg::SharedFocus))
            .label("showcase_text_shared");

        let shared_block = column()
            .gap(6.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(
                        row()
                            .gap(8.0)
                            .cross_align(CrossAlign::Center)
                            .child(theme::badge("Shared", theme::SUCCESS))
                            .child(
                                Text::new("Shared SSoT (TextInput::with_state + TextState)")
                                    .style(theme::subtitle_style()),
                            ),
                    )
                    .child(theme::badge(
                        focus_status_label(self.shared_focus),
                        focus_badge_color(self.shared_focus),
                    )),
            )
            .child(input_frame(shared_input, self.shared_focus, false))
            .child(
                row()
                    .gap(8.0)
                    .cross_align(CrossAlign::Center)
                    .child(theme::pill_button(
                        "Insert JP/Emoji (日本語 ✨)",
                        false,
                        events.emit_any(TextInputMsg::SharedInsertJpEmoji),
                    ))
                    .child(theme::pill_button(
                        "Select All",
                        false,
                        events.emit_any(TextInputMsg::SharedSelectAll),
                    ))
                    .child(theme::pill_button(
                        "Collapse to End",
                        false,
                        events.emit_any(TextInputMsg::SharedCollapseEnd),
                    ))
                    .child(theme::pill_button(
                        "Clear",
                        false,
                        events.emit_any(TextInputMsg::SharedClear),
                    )),
            )
            .child(
                Text::new(format!(
                    "bytes: {shared_bytes} | chars: {shared_chars} | empty: {shared_empty} | selection: ({}, {}) [{}..{}, {shared_sel_kind}]",
                    shared_sel.anchor, shared_sel.focus, shared_range.start, shared_range.end
                ))
                .style(theme::mono_style())
                .color(theme::CYAN),
            )
            .padding_xy(12.0, 10.0)
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_SURFACE)
                    .border(Border::new(1.0, theme::BORDER_SUBTLE)),
            );

        theme::sub_card(
            "1. Three Value-Sync Modes (Single-Line)",
            column()
                .gap(10.0)
                .cross_align(CrossAlign::Stretch)
                .child(uncontrolled_block)
                .child(controlled_block)
                .child(shared_block),
        )
    }

    fn build_multiline_editor_card(&self, events: &EventSender<TextInputMsg>) -> impl View {
        let (editor_lines, editor_chars) = self
            .editor_state
            .with_str(|s| (line_count(s), s.chars().count()));
        let editor_bytes = self.editor_state.len();
        let editor_sel = self.editor_state.selection();
        let editor_range = editor_sel.range();

        let editor_family = if self.editor_monospace {
            FontFamily::Monospace
        } else {
            FontFamily::SansSerif
        };

        let editor_input = TextInput::new("")
            .state(self.editor_state.clone())
            .multiline(self.editor_multiline)
            .style(theme::body_style())
            .font_family(editor_family)
            .font_size(14.0)
            .color(theme::TEXT_PRIMARY)
            .line_height(LineHeight::font_size_relative(1.45))
            .align(self.editor_align)
            .placeholder("Type English, 日本語 (IME composition), or emoji...")
            .placeholder_color(theme::TEXT_MUTED)
            .caret_color(theme::CYAN)
            .caret_width(2.0)
            .selection_color(theme::ACCENT.with_alpha(0.38))
            .on_change(events.map(TextInputMsg::EditorChanged))
            .on_submit(events.map(TextInputMsg::EditorSubmitted))
            .on_focus_change(events.map(TextInputMsg::EditorFocus))
            .label("showcase_multiline_editor");

        let (frame_border_w, frame_border_color) = focus_border_style(self.editor_focus, false);

        let editor_frame = editor_input
            .padding_xy(12.0, 10.0)
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_WELL)
                    .border(Border::new(frame_border_w, frame_border_color)),
            )
            .sized(Length::FULL, Length::px(164.0));

        let controls = row()
            .gap(8.0)
            .cross_align(CrossAlign::Center)
            .child(theme::pill_button(
                if self.editor_multiline {
                    "Wrap: On (Multiline)"
                } else {
                    "Wrap: Off (Single-Line)"
                },
                self.editor_multiline,
                events.emit_any(TextInputMsg::ToggleEditorMultiline),
            ))
            .child(theme::pill_button(
                &format!("Align: {}", align_label(self.editor_align)),
                self.editor_align != TextAlign::Start,
                events.emit_any(TextInputMsg::CycleEditorAlign),
            ))
            .child(theme::pill_button(
                "Monospace",
                self.editor_monospace,
                events.emit_any(TextInputMsg::ToggleEditorMonospace),
            ))
            .child(theme::pill_button(
                "+ Long Token",
                false,
                events.emit_any(TextInputMsg::EditorInsertLongToken),
            ))
            .child(theme::pill_button(
                "+ Newline Block",
                false,
                events.emit_any(TextInputMsg::EditorInsertNewlineBlock),
            ))
            .child(theme::pill_button(
                "Clear",
                false,
                events.emit_any(TextInputMsg::EditorClear),
            ));

        let header_status = row()
            .gap(8.0)
            .main_align(MainAlign::SpaceBetween)
            .cross_align(CrossAlign::Center)
            .child(
                Text::new(format!(
                    "lines: {editor_lines} | bytes: {editor_bytes} | chars: {editor_chars} | sel: ({}, {}) [{}..{}]",
                    editor_sel.anchor, editor_sel.focus, editor_range.start, editor_range.end
                ))
                .style(theme::mono_style())
                .color(theme::TEXT_SECONDARY),
            )
            .child(theme::badge(
                focus_status_label(self.editor_focus),
                focus_badge_color(self.editor_focus),
            ));

        theme::sub_card(
            "2. Multiline Editor — IME, Soft-Wrap & Horizontal Scroll",
            column()
                .gap(10.0)
                .cross_align(CrossAlign::Stretch)
                .child(controls)
                .child(editor_frame)
                .child(header_status)
                .child(
                    Text::new(
                        "TextInput ties soft-wrapping to .multiline(bool) while long unbroken tokens always scroll horizontally. Test IME composition (preedit underline & active clause highlight), Copy/Cut/Paste (Ctrl+C/X/V), Select All (Ctrl+A), word navigation (Ctrl+Arrows), double/triple-click selection, mouse-wheel scroll, and vertical desired_x preservation (Up/Down).",
                    )
                    .style(theme::caption_style()),
                ),
        )
    }

    fn build_states_gallery_card(&self, events: &EventSender<TextInputMsg>) -> impl View {
        // --- 3A. Placeholder Demo ---
        let placeholder_input = TextInput::new("")
            .placeholder("Search clips, tracks, or keyframes (custom INFO placeholder)...")
            .placeholder_color(theme::INFO.with_alpha(0.8))
            .style(theme::body_style())
            .caret_color(theme::INFO)
            .selection_color(theme::INFO.with_alpha(0.32))
            .on_change(events.map(TextInputMsg::PlaceholderChanged))
            .on_submit(events.map(TextInputMsg::PlaceholderSubmitted))
            .on_focus_change(events.map(TextInputMsg::PlaceholderFocus))
            .label("showcase_text_placeholder");

        let placeholder_tile = column()
            .gap(6.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(Text::new("Placeholder Demo").style(theme::subtitle_style()))
                    .child(theme::badge("Placeholder", theme::INFO)),
            )
            .child(input_frame(placeholder_input, self.placeholder_focus, false))
            .child(
                Text::new("Empty buffer renders placeholder text & custom placeholder_color until typed or composing.")
                    .style(theme::caption_style()),
            )
            .padding_xy(12.0, 10.0)
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_SURFACE)
                    .border(Border::new(1.0, theme::BORDER_SUBTLE)),
            );

        // --- 3B. Custom Caret & Selection Colors ---
        let styled_input = TextInput::new("Highlight me: amber 3px caret + purple selection")
            .font_size(14.0)
            .font_weight(FontWeight::MEDIUM)
            .color(theme::TEXT_PRIMARY)
            .caret_color(theme::WARNING)
            .caret_width(3.0)
            .selection_color(theme::PURPLE.with_alpha(0.45))
            .placeholder("Custom caret & selection demo")
            .placeholder_color(theme::TEXT_MUTED)
            .on_change(events.map(TextInputMsg::StyledChanged))
            .on_submit(events.map(TextInputMsg::StyledSubmitted))
            .on_focus_change(events.map(TextInputMsg::StyledFocus))
            .label("showcase_text_styled");

        let styled_tile = column()
            .gap(6.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(
                        Text::new("Custom Caret & Selection").style(theme::subtitle_style()),
                    )
                    .child(theme::badge("3px Caret", theme::WARNING)),
            )
            .child(input_frame(styled_input, self.styled_focus, false))
            .child(
                Text::new("Uses .caret_color(WARNING), .caret_width(3.0), .selection_color(PURPLE @ 45%), and FontWeight::MEDIUM.")
                    .style(theme::caption_style()),
            )
            .padding_xy(12.0, 10.0)
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_SURFACE)
                    .border(Border::new(1.0, theme::BORDER_SUBTLE)),
            );

        // --- 3C. Read-Only ---
        let read_only_input =
            TextInput::new("Read-only token: matcha_live_9f4a2c — click/drag or Ctrl+A / Ctrl+C")
                .read_only(true)
                .style(theme::mono_style())
                .color(theme::TEXT_SECONDARY)
                .selection_color(theme::CYAN.with_alpha(0.35))
                .on_focus_change(events.map(TextInputMsg::ReadOnlyFocus))
                .label("showcase_text_readonly");

        let read_only_tile = column()
            .gap(6.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(Text::new("Read-Only (read_only(true))").style(theme::subtitle_style()))
                    .child(theme::badge(
                        if self.read_only_focus.is_some_and(FocusChange::is_direct) {
                            "Focused • Selectable"
                        } else {
                            "Read-Only"
                        },
                        theme::CYAN,
                    )),
            )
            .child(input_frame(read_only_input, self.read_only_focus, false))
            .child(
                Text::new("Focusable, selectable, and copyable via Ctrl+C; hides caret & OS IME and ignores mutations.")
                    .style(theme::caption_style()),
            )
            .padding_xy(12.0, 10.0)
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_SURFACE)
                    .border(Border::new(1.0, theme::BORDER_SUBTLE)),
            );

        // --- 3D. Disabled ---
        let disabled_input =
            TextInput::new("Disabled field — non-focusable, non-editable, skips Tab traversal")
                .disabled(true)
                .style(theme::body_style())
                .color(theme::TEXT_MUTED)
                .label("showcase_text_disabled");

        let disabled_tile = column()
            .gap(6.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(Text::new("Disabled (disabled(true))").style(theme::subtitle_style()))
                    .child(theme::badge("Disabled", theme::BG_SURFACE_ALT)),
            )
            .child(input_frame(disabled_input, None, true))
            .child(
                Text::new("FocusPolicy::None, no text cursor override, ignores pointer/keyboard/IME input.")
                    .style(theme::caption_style()),
            )
            .padding_xy(12.0, 10.0)
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_SURFACE)
                    .border(Border::new(1.0, theme::BORDER_SUBTLE)),
            );

        // --- 3E. Submission & Change Log ---
        let mut log_col = column()
            .gap(4.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(
                        row()
                            .gap(8.0)
                            .cross_align(CrossAlign::Center)
                            .child(
                                Text::new("Submission & Change Log")
                                    .style(theme::subtitle_style()),
                            )
                            .child(theme::badge(
                                &format!("changes: {}", self.change_count),
                                theme::BG_SURFACE_ALT,
                            ))
                            .child(theme::badge(
                                &format!("submits: {}", self.submit_count),
                                theme::ACCENT,
                            )),
                    )
                    .child(theme::pill_button(
                        "Clear Log",
                        false,
                        events.emit_any(TextInputMsg::ClearLog),
                    )),
            )
            .child(
                Text::new(format!("Latest on_submit: {}", self.last_submit))
                    .style(theme::mono_style())
                    .color(theme::SUCCESS),
            )
            .child(
                Text::new(format!("Latest on_change: {}", self.last_change))
                    .style(theme::mono_style())
                    .color(theme::TEXT_SECONDARY),
            );

        if self.recent_events.is_empty() {
            log_col = log_col.child(
                Text::new("  (interact with any field above to stream live events)")
                    .style(theme::mono_style())
                    .color(theme::TEXT_MUTED),
            );
        } else {
            for line in self.recent_events.iter().rev() {
                log_col = log_col.child(
                    Text::new(format!("  {line}"))
                        .style(theme::mono_style())
                        .color(theme::TEXT_MUTED),
                );
            }
        }

        let log_box = log_col.padding_xy(12.0, 10.0).surface(
            ShapeStyle::rounded(8.0)
                .fill(theme::BG_WELL)
                .border(Border::new(1.0, theme::BORDER_SUBTLE)),
        );

        theme::sub_card(
            "3. States, Styling & Event Log Gallery",
            column()
                .gap(12.0)
                .cross_align(CrossAlign::Stretch)
                .child(
                    row()
                        .gap(12.0)
                        .cross_align(CrossAlign::Stretch)
                        .expand(placeholder_tile, 1.0)
                        .expand(styled_tile, 1.0),
                )
                .child(
                    row()
                        .gap(12.0)
                        .cross_align(CrossAlign::Stretch)
                        .expand(read_only_tile, 1.0)
                        .expand(disabled_tile, 1.0),
                )
                .child(log_box),
        )
    }
}

impl Component for TextInputSection {
    type Message = TextInputMsg;

    fn update(
        &mut self,
        message: Self::Message,
        _ctx: &ModelContext<'_>,
        _events: &EventSender<Self::Message>,
    ) {
        match message {
            TextInputMsg::UncontrolledChanged(val) => {
                self.record_change("Init", &val);
            }
            TextInputMsg::UncontrolledSubmitted(val) => {
                self.uncontrolled_submit_count += 1;
                self.uncontrolled_last_submit = format!("\"{}\"", preview_text(&val, 44));
                self.record_submit("Init", &val);
            }
            TextInputMsg::UncontrolledFocus(fc) => {
                self.uncontrolled_focus = Some(fc);
            }

            TextInputMsg::ControlledChanged(val) => {
                let next = if self.controlled_uppercase {
                    val.to_uppercase()
                } else {
                    val
                };
                self.controlled_value = next;
                let snapshot = self.controlled_value.clone();
                self.record_change("Always", &snapshot);
            }
            TextInputMsg::ControlledSubmitted(val) => {
                self.record_submit("Always", &val);
            }
            TextInputMsg::ControlledFocus(fc) => {
                self.controlled_focus = Some(fc);
            }
            TextInputMsg::ToggleUppercase => {
                self.controlled_uppercase = !self.controlled_uppercase;
                if self.controlled_uppercase {
                    self.controlled_value = self.controlled_value.to_uppercase();
                }
                let state_str = if self.controlled_uppercase {
                    "uppercase filter ON"
                } else {
                    "uppercase filter OFF"
                };
                self.record_action("Always", state_str);
            }
            TextInputMsg::SetControlledPreset => {
                let next = if self.controlled_uppercase {
                    CONTROLLED_PRESET.to_uppercase()
                } else {
                    String::from(CONTROLLED_PRESET)
                };
                self.controlled_value = next;
                self.record_action("Always", "applied preset");
            }
            TextInputMsg::ClearControlled => {
                self.controlled_value.clear();
                self.record_action("Always", "cleared");
            }

            TextInputMsg::SharedChanged(val) => {
                self.record_change("Shared", &val);
            }
            TextInputMsg::SharedSubmitted(val) => {
                self.record_submit("Shared", &val);
            }
            TextInputMsg::SharedFocus(fc) => {
                self.shared_focus = Some(fc);
            }
            TextInputMsg::SharedInsertJpEmoji => {
                insert_at_selection(&self.shared_state, "日本語 ✨");
                self.record_action("Shared", "inserted \"日本語 ✨\" at selection");
            }
            TextInputMsg::SharedSelectAll => {
                let len = self.shared_state.len();
                self.shared_state.set_selection(TextSelection::new(0, len));
                self.record_action("Shared", &format!("select_all (0..{len})"));
            }
            TextInputMsg::SharedCollapseEnd => {
                let len = self.shared_state.len();
                self.shared_state
                    .set_selection(TextSelection::collapsed(len));
                self.record_action("Shared", &format!("collapsed caret to {len}"));
            }
            TextInputMsg::SharedClear => {
                self.shared_state.clear();
                self.record_action("Shared", "cleared TextState");
            }

            TextInputMsg::EditorChanged(val) => {
                self.record_change("Editor", &val);
            }
            TextInputMsg::EditorSubmitted(val) => {
                self.record_submit("Editor", &val);
            }
            TextInputMsg::EditorFocus(fc) => {
                self.editor_focus = Some(fc);
            }
            TextInputMsg::ToggleEditorMultiline => {
                self.editor_multiline = !self.editor_multiline;
                let mode = if self.editor_multiline {
                    "multiline (soft wrap)"
                } else {
                    "single-line (no wrap)"
                };
                self.record_action("Editor", mode);
            }
            TextInputMsg::CycleEditorAlign => {
                self.editor_align = next_align(self.editor_align);
                self.record_action("Editor", &format!("align -> {}", align_label(self.editor_align)));
            }
            TextInputMsg::ToggleEditorMonospace => {
                self.editor_monospace = !self.editor_monospace;
                let fam = if self.editor_monospace {
                    "FontFamily::Monospace"
                } else {
                    "FontFamily::SansSerif"
                };
                self.record_action("Editor", fam);
            }
            TextInputMsg::EditorInsertLongToken => {
                insert_at_selection(&self.editor_state, LONG_UNBROKEN_TOKEN);
                self.record_action("Editor", "inserted long unbroken token");
            }
            TextInputMsg::EditorInsertNewlineBlock => {
                insert_at_selection(&self.editor_state, NEWLINE_BLOCK);
                self.record_action("Editor", "inserted multiline block");
            }
            TextInputMsg::EditorClear => {
                self.editor_state.clear();
                self.record_action("Editor", "cleared editor TextState");
            }

            TextInputMsg::PlaceholderChanged(val) => {
                self.record_change("Placeholder", &val);
            }
            TextInputMsg::PlaceholderSubmitted(val) => {
                self.record_submit("Placeholder", &val);
            }
            TextInputMsg::PlaceholderFocus(fc) => {
                self.placeholder_focus = Some(fc);
            }

            TextInputMsg::StyledChanged(val) => {
                self.record_change("Styled", &val);
            }
            TextInputMsg::StyledSubmitted(val) => {
                self.record_submit("Styled", &val);
            }
            TextInputMsg::StyledFocus(fc) => {
                self.styled_focus = Some(fc);
            }

            TextInputMsg::ReadOnlyFocus(fc) => {
                self.read_only_focus = Some(fc);
            }

            TextInputMsg::ClearLog => {
                self.change_count = 0;
                self.submit_count = 0;
                self.last_change = String::from("(none)");
                self.last_submit = String::from("(none)");
                self.recent_events.clear();
            }
        }
    }

    fn view(
        &mut self,
        _ctx: &ModelContext<'_>,
        events: EventSender<Self::Message>,
    ) -> impl View {
        theme::section_card(
            "4. TextInput, TextState & TextSelection",
            "Headless text editing leaf supporting Init / Always / Shared SSoT sync, multiline IME & horizontal scroll, custom caret/selection styling, and read-only/disabled policies.",
            column()
                .gap(16.0)
                .cross_align(CrossAlign::Stretch)
                .child(self.build_sync_modes_card(&events))
                .child(self.build_multiline_editor_card(&events))
                .child(self.build_states_gallery_card(&events)),
        )
    }
}

fn focus_border_style(focus: Option<FocusChange>, disabled: bool) -> (f32, Color) {
    if disabled {
        (1.0, theme::BORDER_SUBTLE)
    } else if focus.is_some_and(FocusChange::is_focus_visible) {
        (1.75, theme::CYAN)
    } else if focus.is_some_and(FocusChange::is_direct) {
        (1.5, theme::ACCENT)
    } else {
        (1.0, theme::BORDER_STRONG)
    }
}

fn input_frame(input: TextInput, focus: Option<FocusChange>, disabled: bool) -> impl View {
    let fill = if disabled {
        theme::BG_SURFACE_ALT
    } else {
        theme::BG_WELL
    };
    let (border_w, border_color) = focus_border_style(focus, disabled);
    input
        .padding_xy(10.0, 8.0)
        .surface(
            ShapeStyle::rounded(6.0)
                .fill(fill)
                .border(Border::new(border_w, border_color)),
        )
        .width(Length::FULL)
}

fn focus_status_label(focus: Option<FocusChange>) -> &'static str {
    match focus {
        Some(fc) if fc.is_direct() => match fc.reason {
            FocusReason::Keyboard => "Focused (Keyboard)",
            FocusReason::Pointer => "Focused (Pointer)",
            FocusReason::Programmatic => "Focused (Programmatic)",
        },
        _ => "Idle",
    }
}

fn focus_badge_color(focus: Option<FocusChange>) -> Color {
    if focus.is_some_and(FocusChange::is_focus_visible) {
        theme::CYAN
    } else if focus.is_some_and(FocusChange::is_direct) {
        theme::ACCENT
    } else {
        theme::BG_SURFACE_ALT
    }
}

fn insert_at_selection(state: &TextState, insertion: &str) {
    let current = state.text();
    let sel = state.selection().clamped(&current);
    let start = sel.start();
    let end = sel.end();
    let mut next = String::with_capacity(current.len() - (end - start) + insertion.len());
    next.push_str(&current[..start]);
    next.push_str(insertion);
    next.push_str(&current[end..]);
    let new_caret = start + insertion.len();
    state.set_text(next);
    state.set_selection(TextSelection::collapsed(new_caret));
}

fn preview_text(text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (count, ch) in text.chars().enumerate() {
        if count >= max_chars {
            out.push('…');
            break;
        }
        if ch == '\n' {
            out.push('↵');
        } else if ch != '\r' {
            out.push(ch);
        }
    }
    out
}

fn line_count(text: &str) -> usize {
    if text.is_empty() {
        0
    } else {
        text.split('\n').count()
    }
}

const fn next_align(align: TextAlign) -> TextAlign {
    match align {
        TextAlign::Start => TextAlign::Center,
        TextAlign::Center => TextAlign::End,
        TextAlign::End | TextAlign::Justify => TextAlign::Start,
    }
}

const fn align_label(align: TextAlign) -> &'static str {
    match align {
        TextAlign::Start => "Start",
        TextAlign::Center => "Center",
        TextAlign::End => "End",
        TextAlign::Justify => "Justify",
    }
}
