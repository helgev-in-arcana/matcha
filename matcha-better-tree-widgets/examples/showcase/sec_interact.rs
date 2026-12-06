//! Section 3 of the widgets showcase: Interactive Primitives (`matcha_better_tree_widgets::function`).
//!
//! Demonstrates `ClickArea`, `HoverArea`, `DragArea`, `ScrollView` + `ScrollState`,
//! `KeyArea`, state-driven `.visual(|state| ...)`, `.clip(bool)`, `FunctionExt`,
//! and `EventSenderExt`.

use std::collections::VecDeque;

use matcha_better_tree::app::model::ModelContext;
use matcha_better_tree::component::{Component, EventSender};
use matcha_better_tree::widget::{
    CursorIcon, FocusPolicy, FocusReason, Presence, Propagation, View,
};
use matcha_better_tree_widgets::prelude::*;
use matcha_window::event::device_event::{Key, KeyInput, Modifiers, NamedKey};

use crate::theme;

const TIMELINE_WIDTH: f32 = 560.0;
const TIMELINE_HEIGHT: f32 = 76.0;
const CLIP_WIDTH: f32 = 216.0;
const CLIP_HEIGHT: f32 = 52.0;
const CLIP_MAX_X: f32 = TIMELINE_WIDTH - CLIP_WIDTH;
const DEFAULT_CLIP_X: f32 = 48.0;

const SLIDER_WIDTH: f32 = 320.0;
const SLIDER_HEIGHT: f32 = 32.0;
const SLIDER_TRACK_HEIGHT: f32 = 8.0;
const SLIDER_THUMB_SIZE: f32 = 20.0;
const DEFAULT_SLIDER_VALUE: f32 = 42.0;

const PAD_WIDTH: f32 = 260.0;
const PAD_HEIGHT: f32 = 156.0;
const PUCK_SIZE: f32 = 24.0;
const PUCK_HALF: f32 = PUCK_SIZE * 0.5;

const MAX_KEY_LOG: usize = 5;

/// Showcase section demonstrating all non-text-input interaction primitives in `function`.
#[derive(Default)]
pub struct InteractSection {
    // 1. ClickArea state
    btn_disabled: bool,
    btn_clicks: u32,
    btn_long_presses: u32,
    circle_clicks: u32,
    outer_card_clicks: u32,
    inner_pin_clicks: u32,
    inner_pinned: bool,

    // 2. HoverArea state
    hover_presence: Presence,
    hover_entries: u32,
    hover_pointer: Option<[f32; 2]>,

    // 3. DragArea state
    clip_x: Option<f32>,
    clip_drag_origin_x: f32,
    clip_dragging: bool,
    clip_selected: bool,
    clip_clicks: u32,
    clip_muted: bool,
    clip_mute_clicks: u32,
    clip_drags: u32,
    last_timeline_event: Option<String>,
    slider_value: Option<f32>,
    pad_pos: Option<[f32; 2]>,

    // 4. ScrollView + ScrollState state
    horiz_metrics: ScrollMetrics,
    canvas_metrics: ScrollMetrics,
    vert_scroll: ScrollState,
    vert_metrics: ScrollMetrics,

    // 5. KeyArea state
    key_focus: Option<FocusChange>,
    key_modifiers: Modifiers,
    key_counter: i32,
    key_log: VecDeque<String>,
}

/// Messages processed by [`InteractSection`].
#[derive(Clone)]
pub enum InteractMsg {
    // 1. ClickArea
    TogglePrimaryDisabled,
    PrimaryClicked,
    PrimaryLongPressed,
    CircleClicked,
    OuterCardClicked,
    InnerPinClicked,

    // 2. HoverArea
    HoverChanged(Presence),
    HoverPointerMoved([f32; 2]),

    // 3. DragArea
    ClipClicked,
    ClipMuteToggled,
    ClipDragStart,
    ClipDragMove(DragEvent),
    ClipDragEnd(DragEvent),
    ClipDragCancel,
    ResetClip,
    SliderDrag(f32),
    SetSlider(f32),
    PadDrag([f32; 2]),
    ResetPad,

    // 4. ScrollView
    HorizScrolled(ScrollMetrics),
    CanvasScrolled(ScrollMetrics),
    VertScrolled(ScrollMetrics),
    ScrollVertTop,
    ScrollVertMiddle,
    ScrollVertBottom,
    ScrollVertBy(f32),

    // 5. KeyArea
    KeyFocusChanged(FocusChange),
    KeyModifiersChanged(Modifiers),
    KeyPreviewShortcut { delta: i32, entry: String },
    KeyLogEvent(String),
    ResetKeyCounter,
}

impl InteractSection {
    fn clip_x(&self) -> f32 {
        self.clip_x.unwrap_or(DEFAULT_CLIP_X)
    }

    fn slider_value(&self) -> f32 {
        self.slider_value.unwrap_or(DEFAULT_SLIDER_VALUE)
    }

    fn pad_pos(&self) -> [f32; 2] {
        self.pad_pos.unwrap_or([PAD_WIDTH * 0.5, PAD_HEIGHT * 0.5])
    }

    fn push_key_log(&mut self, entry: String) {
        self.key_log.push_front(entry);
        while self.key_log.len() > MAX_KEY_LOG {
            let _ = self.key_log.pop_back();
        }
    }

    fn build_click_sub_card(&self, events: &EventSender<InteractMsg>) -> impl View {
        let disabled = self.btn_disabled;

        // 1a. Stateful primary button with distinct idle/hovered/pressed/focus_visible/disabled visuals
        let primary_btn = Text::new(if disabled {
            "Disabled Button"
        } else {
            "Stateful Action"
        })
        .style(theme::body_style())
        .color(if disabled {
            theme::TEXT_MUTED
        } else {
            theme::TEXT_PRIMARY
        })
        .wrap(TextWrap::NoWrap)
        .padding_xy(16.0, 10.0)
        .click_area()
        .disabled(disabled)
        .visual(|s: ClickState| {
            let bg = if s.disabled {
                theme::BG_SURFACE_ALT
            } else if s.pressed {
                theme::ACCENT_PRESSED
            } else if s.hovered {
                theme::ACCENT_HOVER
            } else {
                theme::ACCENT
            };
            let (bw, border) = if s.disabled {
                (1.0, theme::BORDER_SUBTLE)
            } else if s.focus_visible {
                (2.5, theme::CYAN)
            } else if s.pressed {
                (1.5, theme::TEXT_PRIMARY)
            } else if s.hovered {
                (1.5, theme::BORDER_STRONG)
            } else {
                (1.0, theme::ACCENT_HOVER)
            };
            ShapeStyle::rounded(8.0)
                .fill(bg)
                .stroke(bw, border)
                .opacity(if s.disabled { 0.55 } else { 1.0 })
        })
        .on_click(events.emit_any(InteractMsg::PrimaryClicked))
        .on_long_press(events.emit_any(InteractMsg::PrimaryLongPressed));

        let toggle_btn = theme::pill_button(
            if disabled { "Enable" } else { "Disable" },
            disabled,
            events.emit_any(InteractMsg::TogglePrimaryDisabled),
        );

        let primary_panel = column()
            .gap(10.0)
            .child(
                Text::new("Stateful Button + Focus Ring")
                    .style(theme::subtitle_style()),
            )
            .child(
                row()
                    .gap(10.0)
                    .cross_align(CrossAlign::Center)
                    .child(primary_btn)
                    .child(toggle_btn),
            )
            .child(
                row()
                    .gap(8.0)
                    .cross_align(CrossAlign::Center)
                    .child(theme::badge(
                        &format!("Clicks: {}", self.btn_clicks),
                        theme::ACCENT,
                    ))
                    .child(theme::badge(
                        &format!("Long: {}", self.btn_long_presses),
                        theme::PURPLE,
                    )),
            )
            .child(
                Text::new("Hover, press, hold for long-press, or press Tab + Enter/Space for keyboard focus ring.")
                    .style(theme::caption_style()),
            )
            .padding_all(12.0)
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_CARD)
                    .stroke(1.0, theme::BORDER_SUBTLE),
            );

        // 1b. Circular button with ClickArea::with_hit_shape(ShapeStyle::circle()) + .clip(true)
        let circle_content = Stack::new()
            .alignment(Alignment::CENTER)
            .aligned(
                Graphic::new(ShapeStyle::rect().fill(theme::TEXT_PRIMARY.with_alpha(0.14)))
                    .sized_px(88.0, 26.0),
                Alignment::TOP_CENTER,
            )
            .aligned(
                column()
                    .gap(2.0)
                    .cross_align(CrossAlign::Center)
                    .child(
                        Text::new("Circle")
                            .style(theme::caption_style())
                            .color(theme::TEXT_PRIMARY)
                            .wrap(TextWrap::NoWrap),
                    )
                    .child(
                        Text::new(format!("{}", self.circle_clicks))
                            .style(theme::title_style())
                            .color(theme::TEXT_PRIMARY)
                            .wrap(TextWrap::NoWrap),
                    ),
                Alignment::CENTER,
            )
            .sized_px(88.0, 88.0);

        let circle_btn = ClickArea::with_hit_shape(circle_content, ShapeStyle::circle())
            .visual(|s: ClickState| {
                let bg = if s.pressed {
                    theme::PURPLE.lerp(Color::BLACK, 0.2)
                } else if s.hovered {
                    theme::PURPLE.lerp(Color::WHITE, 0.14)
                } else {
                    theme::PURPLE
                };
                let (bw, border) = if s.focus_visible {
                    (2.5, theme::CYAN)
                } else if s.hovered || s.pressed {
                    (2.0, theme::TEXT_PRIMARY)
                } else {
                    (1.5, theme::BORDER_STRONG)
                };
                ShapeStyle::circle().fill(bg).stroke(bw, border)
            })
            .clip(true)
            .on_click(events.emit_any(InteractMsg::CircleClicked));

        let circle_frame = circle_btn.surface(
            ShapeStyle::rect()
                .fill(theme::BG_WELL)
                .stroke(1.0, theme::BORDER_SUBTLE),
        );

        let circle_panel = column()
            .gap(10.0)
            .cross_align(CrossAlign::Center)
            .child(
                Text::new("Circle Hit-Shape + Clip")
                    .style(theme::subtitle_style()),
            )
            .child(circle_frame)
            .child(
                Text::new("Corners outside the circle ignore hover & click; top band is clipped.")
                    .style(theme::caption_style())
                    .align(TextAlign::Center),
            )
            .padding_all(12.0)
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_CARD)
                    .stroke(1.0, theme::BORDER_SUBTLE),
            );

        // 1c. Nested parent ClickArea containing an independent child ClickArea
        let pinned = self.inner_pinned;
        let inner_pin_btn = Text::new(if pinned { "Pinned" } else { "Pin" })
            .style(theme::caption_style())
            .color(theme::TEXT_PRIMARY)
            .wrap(TextWrap::NoWrap)
            .padding_xy(10.0, 5.0)
            .click_area()
            .visual(move |s: ClickState| {
                let bg = if pinned {
                    if s.pressed {
                        theme::WARNING.lerp(Color::BLACK, 0.2)
                    } else if s.hovered {
                        theme::WARNING.lerp(Color::WHITE, 0.12)
                    } else {
                        theme::WARNING
                    }
                } else if s.pressed {
                    theme::BG_WELL
                } else if s.hovered {
                    theme::BG_SURFACE_ALT
                } else {
                    theme::BG_CARD
                };
                let border = if s.focus_visible {
                    theme::CYAN
                } else if pinned {
                    theme::WARNING
                } else {
                    theme::BORDER_STRONG
                };
                ShapeStyle::rounded(6.0)
                    .fill(bg)
                    .stroke(if s.focus_visible { 2.0 } else { 1.0 }, border)
            })
            .on_click(events.emit_any(InteractMsg::InnerPinClicked));

        let nested_card = column()
            .gap(8.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(
                        Text::new("Outer Card Click")
                            .style(theme::body_style())
                            .color(theme::TEXT_PRIMARY),
                    )
                    .child(inner_pin_btn),
            )
            .child(
                Text::new("Click anywhere on the card vs. the inner Pin button.")
                    .style(theme::caption_style()),
            )
            .padding_all(12.0)
            .click_area()
            .visual(|s: ClickState| {
                let bg = if s.pressed {
                    theme::BG_WELL
                } else if s.hovered {
                    theme::BG_SURFACE_ALT
                } else {
                    theme::BG_SURFACE
                };
                let (bw, border) = if s.focus_visible {
                    (2.0, theme::CYAN)
                } else if s.pressed {
                    (1.5, theme::ACCENT)
                } else if s.hovered {
                    (1.5, theme::BORDER_STRONG)
                } else {
                    (1.0, theme::BORDER_SUBTLE)
                };
                ShapeStyle::rounded(8.0).fill(bg).stroke(bw, border)
            })
            .on_click(events.emit_any(InteractMsg::OuterCardClicked));

        let nested_panel = column()
            .gap(10.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                Text::new("Nested ClickAreas (No Double-Fire)")
                    .style(theme::subtitle_style()),
            )
            .child(nested_card)
            .child(
                row()
                    .gap(8.0)
                    .cross_align(CrossAlign::Center)
                    .child(theme::badge(
                        &format!("Outer: {}", self.outer_card_clicks),
                        theme::INFO,
                    ))
                    .child(theme::badge(
                        &format!("Inner: {}", self.inner_pin_clicks),
                        if pinned {
                            theme::WARNING
                        } else {
                            theme::BG_SURFACE_ALT
                        },
                    )),
            )
            .padding_all(12.0)
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_CARD)
                    .stroke(1.0, theme::BORDER_SUBTLE),
            );

        theme::sub_card(
            "1. ClickArea — .visual(ClickState), Focus Ring, Hit-Shape & Nesting",
            row()
                .gap(12.0)
                .cross_align(CrossAlign::Stretch)
                .expand(primary_panel, 1.2)
                .expand(circle_panel, 0.9)
                .expand(nested_panel, 1.2),
        )
    }

    fn build_hover_sub_card(&self, events: &EventSender<InteractMsg>) -> impl View {
        // 2a. Zero-rebuild local visual hover cards
        let local_specs = [
            ("Accent Glow", "Pure .visual(HoverState) — 0 rebuilds", theme::ACCENT),
            ("Success Glow", "Local PartialEq render diff only", theme::SUCCESS),
            ("Cyan Glow", "Passive observer — never consumes clicks", theme::CYAN),
        ];

        let mut local_row = row().gap(10.0).cross_align(CrossAlign::Stretch);
        for (title, desc, accent) in local_specs {
            let card = column()
                .gap(4.0)
                .child(
                    row()
                        .gap(6.0)
                        .main_align(MainAlign::SpaceBetween)
                        .cross_align(CrossAlign::Center)
                        .child(Text::new(title).style(theme::body_style()))
                        .child(theme::badge("0-rebuild", accent)),
                )
                .child(Text::new(desc).style(theme::caption_style()))
                .padding_all(12.0)
                .hover_area()
                .cursor(CursorIcon::Pointer)
                .visual(move |s: HoverState| {
                    let bg = if s.hovered {
                        theme::BG_SURFACE_ALT.lerp(accent, 0.16)
                    } else {
                        theme::BG_CARD
                    };
                    let (bw, border) = if s.hovered {
                        (1.5, accent)
                    } else {
                        (1.0, theme::BORDER_SUBTLE)
                    };
                    ShapeStyle::rounded(8.0).fill(bg).stroke(bw, border)
                });
            local_row = local_row.expand(card, 1.0);
        }

        // 2b. Callback-wired hover card reporting Presence, entry count, and local pointer coords
        let presence_label = presence_name(self.hover_presence);
        let presence_color = match self.hover_presence {
            Presence::Direct => theme::SUCCESS,
            Presence::Descendant => theme::INFO,
            Presence::None => theme::BG_SURFACE_ALT,
        };
        let coord_text = match self.hover_pointer {
            Some([x, y]) => format!("local ({x:.1}, {y:.1})"),
            None => String::from("local (—, —)"),
        };

        let wired_card = row()
            .gap(12.0)
            .main_align(MainAlign::SpaceBetween)
            .cross_align(CrossAlign::Center)
            .child(
                column()
                    .gap(4.0)
                    .child(
                        Text::new("Callback-Wired Hover Zone (on_hover_change + on_pointer_move)")
                            .style(theme::body_style()),
                    )
                    .child(
                        Text::new("Move the cursor inside to stream widget-local coordinates and track hover entries.")
                            .style(theme::caption_style()),
                    ),
            )
            .child(
                row()
                    .gap(8.0)
                    .cross_align(CrossAlign::Center)
                    .child(theme::badge(
                        &format!("Presence: {presence_label}"),
                        presence_color,
                    ))
                    .child(theme::badge(
                        &format!("Entries: {}", self.hover_entries),
                        theme::ACCENT,
                    ))
                    .child(
                        Text::new(coord_text)
                            .style(theme::mono_style())
                            .wrap(TextWrap::NoWrap),
                    ),
            )
            .padding_all(12.0)
            .hover_area()
            .cursor(CursorIcon::Crosshair)
            .visual(|s: HoverState| {
                let bg = if s.hovered {
                    theme::BG_SURFACE_ALT.lerp(theme::INFO, 0.14)
                } else {
                    theme::BG_WELL
                };
                let (bw, border) = if s.hovered {
                    (1.5, theme::INFO)
                } else {
                    (1.0, theme::BORDER_SUBTLE)
                };
                ShapeStyle::rounded(8.0).fill(bg).stroke(bw, border)
            })
            .on_hover_change(events.map(InteractMsg::HoverChanged))
            .on_pointer_move(events.map(InteractMsg::HoverPointerMoved));

        theme::sub_card(
            "2. HoverArea — Zero-Rebuild .visual(HoverState) & Live Callbacks",
            column()
                .gap(12.0)
                .cross_align(CrossAlign::Stretch)
                .child(local_row)
                .child(wired_card),
        )
    }

    fn build_drag_sub_card(&self, events: &EventSender<InteractMsg>) -> impl View {
        // 3a. Video-editor-style Timeline Clip:
        // outer ClickArea (select) -> DragArea (threshold 4px, slide X) -> inner Mute ClickArea
        let clip_x = self.clip_x();
        let clip_selected = self.clip_selected;
        let clip_muted = self.clip_muted;

        let mute_btn = Text::new(if clip_muted { "Muted" } else { "Mute" })
            .style(theme::caption_style())
            .color(theme::TEXT_PRIMARY)
            .wrap(TextWrap::NoWrap)
            .padding_xy(8.0, 4.0)
            .click_area()
            .visual(move |s: ClickState| {
                let bg = if clip_muted {
                    if s.pressed {
                        theme::DANGER.lerp(Color::BLACK, 0.2)
                    } else if s.hovered {
                        theme::DANGER.lerp(Color::WHITE, 0.14)
                    } else {
                        theme::DANGER
                    }
                } else if s.pressed {
                    theme::BG_WELL
                } else if s.hovered {
                    theme::BG_SURFACE_ALT
                } else {
                    theme::BG_CARD
                };
                let border = if s.focus_visible {
                    theme::CYAN
                } else if clip_muted {
                    theme::DANGER
                } else {
                    theme::BORDER_STRONG
                };
                ShapeStyle::rounded(5.0)
                    .fill(bg)
                    .stroke(if s.focus_visible { 2.0 } else { 1.0 }, border)
            })
            .on_click(events.emit_any(InteractMsg::ClipMuteToggled));

        let clip_body = row()
            .gap(8.0)
            .main_align(MainAlign::SpaceBetween)
            .cross_align(CrossAlign::Center)
            .child(
                column()
                    .gap(2.0)
                    .child(
                        Text::new(if clip_muted {
                            "Track 01 (Muted)"
                        } else {
                            "Track 01 — Clip A"
                        })
                        .style(theme::caption_style())
                        .color(if clip_muted {
                            theme::TEXT_MUTED
                        } else {
                            theme::TEXT_PRIMARY
                        })
                        .wrap(TextWrap::NoWrap),
                    )
                    .child(
                        Text::new(format!(
                            "x={clip_x:.0}px · {}",
                            if self.clip_dragging {
                                "DRAGGING"
                            } else if clip_selected {
                                "SELECTED"
                            } else {
                                "IDLE"
                            }
                        ))
                        .style(theme::mono_style())
                        .color(theme::TEXT_SECONDARY)
                        .wrap(TextWrap::NoWrap),
                    ),
            )
            .child(mute_btn)
            .padding_xy(10.0, 6.0)
            .sized_px(CLIP_WIDTH, CLIP_HEIGHT);

        let timeline_clip = clip_body
            .drag_area()
            .threshold(4.0)
            .cursor(Some(CursorIcon::Grab))
            .dragging_cursor(Some(CursorIcon::Grabbing))
            .clip(true)
            .visual(move |s: DragState| {
                let base_bg = if clip_muted {
                    theme::BG_SURFACE_ALT
                } else if clip_selected {
                    theme::ACCENT.lerp(theme::BG_SURFACE, 0.45)
                } else {
                    theme::PURPLE.lerp(theme::BG_SURFACE, 0.55)
                };
                let bg = if s.dragging {
                    base_bg.lerp(theme::WARNING, 0.28)
                } else if s.pending {
                    base_bg.lerp(theme::CYAN, 0.22)
                } else if s.hovered {
                    base_bg.lerp(Color::WHITE, 0.08)
                } else {
                    base_bg
                };
                let (bw, border) = if s.dragging {
                    (2.5, theme::WARNING)
                } else if s.pending {
                    (2.0, theme::CYAN)
                } else if clip_selected {
                    (2.0, theme::ACCENT_HOVER)
                } else if s.hovered {
                    (1.5, theme::BORDER_STRONG)
                } else {
                    (1.0, theme::BORDER_SUBTLE)
                };
                ShapeStyle::rounded(7.0).fill(bg).stroke(bw, border)
            })
            .on_drag_start(events.emit_any(InteractMsg::ClipDragStart))
            .on_drag_move(events.map(InteractMsg::ClipDragMove))
            .on_drag_end(events.map(InteractMsg::ClipDragEnd))
            .on_drag_cancel(events.emit_any(InteractMsg::ClipDragCancel))
            .click_area()
            .cursor(Some(CursorIcon::Grab))
            .on_click(events.emit_any(InteractMsg::ClipClicked));

        let mut timeline_stack = Stack::new();
        for tick in 0..=4 {
            let x = (tick as f32) * (TIMELINE_WIDTH / 4.0);
            timeline_stack = timeline_stack.positioned(
                Graphic::new(ShapeStyle::rect().fill(theme::BORDER_SUBTLE))
                    .sized_px(1.0, TIMELINE_HEIGHT),
                Some(x),
                Some(0.0),
                None,
                None,
            );
            timeline_stack = timeline_stack.positioned(
                Text::new(format!("0{}:00", tick * 2))
                    .style(theme::mono_style())
                    .color(theme::TEXT_MUTED)
                    .wrap(TextWrap::NoWrap),
                Some(x + 4.0),
                Some(2.0),
                None,
                None,
            );
        }
        timeline_stack = timeline_stack.positioned(
            timeline_clip,
            Some(clip_x),
            Some(16.0),
            None,
            None,
        );

        let timeline_track = SizedBox::fixed(TIMELINE_WIDTH, TIMELINE_HEIGHT, timeline_stack)
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_WELL)
                    .stroke(1.0, theme::BORDER_STRONG),
            )
            .clip(true);

        let last_event_text = self
            .last_timeline_event
            .as_deref()
            .unwrap_or("Click clip to select · Drag >4px to slide (cancels click) · Click Mute independently");

        let timeline_panel = column()
            .gap(10.0)
            .child(
                row()
                    .gap(10.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(
                        Text::new("Timeline Track — Two-Stage Capture (threshold 4px + Nested ClickAreas)")
                            .style(theme::subtitle_style()),
                    )
                    .child(theme::pill_button(
                        "Reset Clip",
                        false,
                        events.emit_any(InteractMsg::ResetClip),
                    )),
            )
            .child(timeline_track)
            .child(
                row()
                    .gap(8.0)
                    .cross_align(CrossAlign::Center)
                    .child(theme::badge(&format!("X: {clip_x:.1}px"), theme::CYAN))
                    .child(theme::badge(
                        &format!(
                            "Selected: {} ({})",
                            if clip_selected { "Yes" } else { "No" },
                            self.clip_clicks
                        ),
                        if clip_selected {
                            theme::ACCENT
                        } else {
                            theme::BG_SURFACE_ALT
                        },
                    ))
                    .child(theme::badge(
                        &format!(
                            "Muted: {} ({})",
                            if clip_muted { "Yes" } else { "No" },
                            self.clip_mute_clicks
                        ),
                        if clip_muted {
                            theme::DANGER
                        } else {
                            theme::BG_SURFACE_ALT
                        },
                    ))
                    .child(theme::badge(
                        &format!("Drags: {}", self.clip_drags),
                        theme::WARNING,
                    )),
            )
            .child(Text::new(last_event_text).style(theme::caption_style()))
            .padding_all(12.0)
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_CARD)
                    .stroke(1.0, theme::BORDER_SUBTLE),
            );

        // 3b. Custom Horizontal Slider (DragArea threshold 0.0)
        let slider_val = self.slider_value();
        let fill_w = (SLIDER_WIDTH * (slider_val / 100.0)).clamp(0.0, SLIDER_WIDTH);
        let thumb_x = (fill_w - SLIDER_THUMB_SIZE * 0.5).clamp(0.0, SLIDER_WIDTH - SLIDER_THUMB_SIZE);
        let rail_top = (SLIDER_HEIGHT - SLIDER_TRACK_HEIGHT) * 0.5;
        let thumb_top = (SLIDER_HEIGHT - SLIDER_THUMB_SIZE) * 0.5;

        let slider_stack = Stack::new()
            .positioned(
                Graphic::new(
                    ShapeStyle::rounded(4.0)
                        .fill(theme::BG_WELL)
                        .stroke(1.0, theme::BORDER_STRONG),
                )
                .sized_px(SLIDER_WIDTH, SLIDER_TRACK_HEIGHT),
                Some(0.0),
                Some(rail_top),
                None,
                None,
            )
            .positioned(
                Graphic::new(
                    ShapeStyle::rounded(4.0)
                        .fill(LinearGradient::horizontal(theme::ACCENT, theme::CYAN)),
                )
                .sized_px(fill_w, SLIDER_TRACK_HEIGHT),
                Some(0.0),
                Some(rail_top),
                None,
                None,
            )
            .positioned(
                Graphic::new(
                    ShapeStyle::circle()
                        .fill(theme::TEXT_PRIMARY)
                        .stroke(2.5, theme::ACCENT),
                )
                .sized_px(SLIDER_THUMB_SIZE, SLIDER_THUMB_SIZE),
                Some(thumb_x),
                Some(thumb_top),
                None,
                None,
            );

        let slider_area = SizedBox::fixed(SLIDER_WIDTH, SLIDER_HEIGHT, slider_stack)
            .drag_area()
            .threshold(0.0)
            .cursor(Some(CursorIcon::ResizeHorizontal))
            .dragging_cursor(Some(CursorIcon::Grabbing))
            .visual(|s: DragState| {
                let bg = if s.dragging {
                    theme::ACCENT.with_alpha(0.14)
                } else if s.hovered {
                    theme::ACCENT.with_alpha(0.07)
                } else {
                    Color::TRANSPARENT
                };
                ShapeStyle::rounded(8.0).fill(bg)
            })
            .on_drag_start(events.map(|e: DragEvent| InteractMsg::SliderDrag(e.position[0])))
            .on_drag_move(events.map(|e: DragEvent| InteractMsg::SliderDrag(e.position[0])));

        let slider_panel = column()
            .gap(10.0)
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(
                        Text::new("Horizontal Slider (threshold 0px)")
                            .style(theme::subtitle_style()),
                    )
                    .child(theme::badge(&format!("{slider_val:.0}%"), theme::ACCENT)),
            )
            .child(slider_area)
            .child(
                row()
                    .gap(8.0)
                    .child(theme::pill_button(
                        "0%",
                        slider_val <= 0.5,
                        events.emit_any(InteractMsg::SetSlider(0.0)),
                    ))
                    .child(theme::pill_button(
                        "50%",
                        (slider_val - 50.0).abs() < 0.5,
                        events.emit_any(InteractMsg::SetSlider(50.0)),
                    ))
                    .child(theme::pill_button(
                        "100%",
                        slider_val >= 99.5,
                        events.emit_any(InteractMsg::SetSlider(100.0)),
                    )),
            )
            .child(
                Text::new("Click or drag anywhere along the track for immediate 0..100 scrubbing.")
                    .style(theme::caption_style()),
            )
            .padding_all(12.0)
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_CARD)
                    .stroke(1.0, theme::BORDER_SUBTLE),
            );

        // 3c. 2D XY Drag Pad
        let [px, py] = self.pad_pos();
        let puck_left = (px - PUCK_HALF).clamp(0.0, PAD_WIDTH - PUCK_SIZE);
        let puck_top = (py - PUCK_HALF).clamp(0.0, PAD_HEIGHT - PUCK_SIZE);

        let pad_stack = Stack::new()
            // Static center axes
            .positioned(
                Graphic::new(ShapeStyle::rect().fill(theme::BORDER_SUBTLE))
                    .sized_px(1.0, PAD_HEIGHT),
                Some(PAD_WIDTH * 0.5),
                Some(0.0),
                None,
                None,
            )
            .positioned(
                Graphic::new(ShapeStyle::rect().fill(theme::BORDER_SUBTLE))
                    .sized_px(PAD_WIDTH, 1.0),
                Some(0.0),
                Some(PAD_HEIGHT * 0.5),
                None,
                None,
            )
            // Live crosshair tracking puck center
            .positioned(
                Graphic::new(ShapeStyle::rect().fill(theme::CYAN.with_alpha(0.32)))
                    .sized_px(1.0, PAD_HEIGHT),
                Some(puck_left + PUCK_HALF),
                Some(0.0),
                None,
                None,
            )
            .positioned(
                Graphic::new(ShapeStyle::rect().fill(theme::CYAN.with_alpha(0.32)))
                    .sized_px(PAD_WIDTH, 1.0),
                Some(0.0),
                Some(puck_top + PUCK_HALF),
                None,
                None,
            )
            // Circular puck
            .positioned(
                Graphic::new(
                    ShapeStyle::circle()
                        .fill(theme::CYAN)
                        .stroke(2.0, theme::TEXT_PRIMARY),
                )
                .sized_px(PUCK_SIZE, PUCK_SIZE),
                Some(puck_left),
                Some(puck_top),
                None,
                None,
            );

        let pad_area = SizedBox::fixed(PAD_WIDTH, PAD_HEIGHT, pad_stack)
            .drag_area()
            .threshold(0.0)
            .cursor(Some(CursorIcon::Crosshair))
            .dragging_cursor(Some(CursorIcon::Move))
            .clip(true)
            .visual(|s: DragState| {
                let (bw, border) = if s.dragging {
                    (2.0, theme::CYAN)
                } else if s.hovered {
                    (1.5, theme::BORDER_STRONG)
                } else {
                    (1.0, theme::BORDER_SUBTLE)
                };
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_WELL)
                    .stroke(bw, border)
            })
            .on_drag_start(events.map(|e: DragEvent| InteractMsg::PadDrag(e.position)))
            .on_drag_move(events.map(|e: DragEvent| InteractMsg::PadDrag(e.position)));

        let pad_panel = column()
            .gap(10.0)
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(Text::new("2D XY Drag Pad").style(theme::subtitle_style()))
                    .child(theme::pill_button(
                        "Reset",
                        false,
                        events.emit_any(InteractMsg::ResetPad),
                    )),
            )
            .child(
                row()
                    .gap(12.0)
                    .cross_align(CrossAlign::Center)
                    .child(pad_area)
                    .child(
                        column()
                            .gap(6.0)
                            .child(theme::badge(&format!("X: {px:.1}"), theme::CYAN))
                            .child(theme::badge(&format!("Y: {py:.1}"), theme::PURPLE))
                            .child(
                                Text::new(format!(
                                    "Norm: ({:.2}, {:.2})",
                                    px / PAD_WIDTH,
                                    py / PAD_HEIGHT
                                ))
                                .style(theme::mono_style()),
                            ),
                    ),
            )
            .padding_all(12.0)
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_CARD)
                    .stroke(1.0, theme::BORDER_SUBTLE),
            );

        theme::sub_card(
            "3. DragArea — Two-Stage Capture, Timeline Clip, Slider & 2D Pad",
            column()
                .gap(12.0)
                .cross_align(CrossAlign::Stretch)
                .child(timeline_panel)
                .child(
                    row()
                        .gap(12.0)
                        .cross_align(CrossAlign::Stretch)
                        .expand(slider_panel, 1.0)
                        .expand(pad_panel, 1.1),
                ),
        )
    }

    fn build_scroll_sub_card(&self, events: &EventSender<InteractMsg>) -> impl View {
        // 4a. Horizontal Scroll Strip (ScrollAxis::Horizontal with wheel-swap enabled)
        let palette = [
            theme::ACCENT,
            theme::PURPLE,
            theme::CYAN,
            theme::SUCCESS,
            theme::WARNING,
            theme::DANGER,
            theme::INFO,
        ];
        let mut strip_row = row().gap(10.0).cross_align(CrossAlign::Center);
        for idx in 0..14usize {
            let accent = palette[idx % palette.len()];
            let card = column()
                .gap(4.0)
                .main_align(MainAlign::Center)
                .child(theme::badge(&format!("Card {:02}", idx + 1), accent))
                .child(
                    Text::new(format!("Item #{}", idx + 1))
                        .style(theme::body_style())
                        .wrap(TextWrap::NoWrap),
                )
                .padding_all(10.0)
                .sized_px(148.0, 80.0)
                .surface(
                    ShapeStyle::rounded(8.0)
                        .fill(theme::BG_SURFACE.lerp(accent, 0.12))
                        .stroke(1.0, accent.with_alpha(0.65)),
                );
            strip_row = strip_row.child(card);
        }

        let horiz_scroll = strip_row
            .padding_all(10.0)
            .scroll_horizontal()
            .wheel_swap_for_horizontal(true)
            .on_scroll(events.map(InteractMsg::HorizScrolled))
            .width(Length::FULL)
            .height(Length::px(102.0))
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_WELL)
                    .stroke(1.0, theme::BORDER_SUBTLE),
            )
            .clip(true);

        let horiz_max = self.horiz_metrics.max_offset();
        let horiz_block = column()
            .gap(6.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(
                        Text::new("Horizontal Scroll Strip (ScrollAxis::Horizontal · wheel-swap enabled)")
                            .style(theme::subtitle_style()),
                    )
                    .child(
                        Text::new(format!(
                            "offset.x: {:.0} / {:.0} px",
                            self.horiz_metrics.offset.x, horiz_max.x
                        ))
                        .style(theme::mono_style()),
                    ),
            )
            .child(horiz_scroll);

        // 4b. 2D Pan/Scroll Canvas (ScrollAxis::Both)
        let mut grid_col = column().gap(6.0);
        for r in 0..10usize {
            let mut grid_row = row().gap(6.0);
            for c in 0..16usize {
                let tint = palette[(r + c) % palette.len()];
                let tile = Text::new(format!("R{:02}·C{:02}", r + 1, c + 1))
                    .style(theme::mono_style())
                    .color(theme::TEXT_PRIMARY)
                    .wrap(TextWrap::NoWrap)
                    .center()
                    .sized_px(86.0, 44.0)
                    .surface(
                        ShapeStyle::rounded(6.0)
                            .fill(theme::BG_SURFACE.lerp(tint, 0.18))
                            .stroke(1.0, tint.with_alpha(0.45)),
                    );
                grid_row = grid_row.child(tile);
            }
            grid_col = grid_col.child(grid_row);
        }

        let canvas_scroll = grid_col
            .padding_all(8.0)
            .scroll_view()
            .axis(ScrollAxis::Both)
            .on_scroll(events.map(InteractMsg::CanvasScrolled))
            .width(Length::FULL)
            .height(Length::px(196.0))
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_WELL)
                    .stroke(1.0, theme::BORDER_SUBTLE),
            )
            .clip(true);

        let canvas_max = self.canvas_metrics.max_offset();
        let canvas_block = column()
            .gap(6.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(
                        Text::new("2D Pan/Scroll Canvas (ScrollAxis::Both · 10×16 Tile Grid)")
                            .style(theme::subtitle_style()),
                    )
                    .child(
                        Text::new(format!(
                            "offset: ({:.0}, {:.0}) / max ({:.0}, {:.0})",
                            self.canvas_metrics.offset.x,
                            self.canvas_metrics.offset.y,
                            canvas_max.x,
                            canvas_max.y
                        ))
                        .style(theme::mono_style()),
                    ),
            )
            .child(canvas_scroll);

        // 4c. Nested Vertical ScrollView with Shared ScrollState + Programmatic Control
        let mut vert_list = column().gap(6.0).cross_align(CrossAlign::Stretch);
        for i in 1..=24usize {
            let row_bg = if i % 2 == 0 {
                theme::BG_SURFACE_ALT
            } else {
                theme::BG_SURFACE
            };
            let accent = palette[i % palette.len()];
            let item = row()
                .gap(10.0)
                .main_align(MainAlign::SpaceBetween)
                .cross_align(CrossAlign::Center)
                .child(
                    row()
                        .gap(8.0)
                        .cross_align(CrossAlign::Center)
                        .child(theme::badge(&format!("#{i:02}"), accent))
                        .child(
                            Text::new(format!("Scrollable nested row {i:02} of 24"))
                                .style(theme::body_style()),
                        ),
                )
                .child(
                    Text::new(format!("y ≈ {}px", (i - 1) * 42))
                        .style(theme::mono_style())
                        .color(theme::TEXT_MUTED),
                )
                .padding_xy(10.0, 7.0)
                .surface(
                    ShapeStyle::rounded(6.0)
                        .fill(row_bg)
                        .stroke(1.0, theme::BORDER_SUBTLE),
                );
            vert_list = vert_list.child(item);
        }

        let vert_scroll_view = vert_list
            .padding_all(8.0)
            .scroll_vertical()
            .state(self.vert_scroll.clone())
            .on_scroll(events.map(InteractMsg::VertScrolled))
            .width(Length::FULL)
            .height(Length::px(188.0))
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_WELL)
                    .stroke(1.0, theme::BORDER_SUBTLE),
            )
            .clip(true);

        let live_metrics = {
            let state_metrics = self.vert_scroll.metrics();
            if state_metrics.viewport_size[1] > 0.0 || self.vert_metrics.viewport_size[1] <= 0.0 {
                state_metrics
            } else {
                self.vert_metrics
            }
        };
        let live_max = live_metrics.max_offset();

        let vert_block = column()
            .gap(8.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(
                        Text::new("Nested Vertical ScrollView + Shared ScrollState")
                            .style(theme::subtitle_style()),
                    )
                    .child(
                        row()
                            .gap(6.0)
                            .child(theme::pill_button(
                                "Top",
                                live_metrics.offset.y <= 1.0,
                                events.emit_any(InteractMsg::ScrollVertTop),
                            ))
                            .child(theme::pill_button(
                                "Middle",
                                live_max.y > 0.0
                                    && (live_metrics.offset.y - live_max.y * 0.5).abs() < 20.0,
                                events.emit_any(InteractMsg::ScrollVertMiddle),
                            ))
                            .child(theme::pill_button(
                                "Bottom",
                                live_max.y > 0.0
                                    && (live_metrics.offset.y - live_max.y).abs() <= 1.0,
                                events.emit_any(InteractMsg::ScrollVertBottom),
                            ))
                            .child(theme::pill_button(
                                "-80px",
                                false,
                                events.emit_any(InteractMsg::ScrollVertBy(-80.0)),
                            ))
                            .child(theme::pill_button(
                                "+80px",
                                false,
                                events.emit_any(InteractMsg::ScrollVertBy(80.0)),
                            )),
                    ),
            )
            .child(vert_scroll_view)
            .child(
                row()
                    .gap(8.0)
                    .cross_align(CrossAlign::Center)
                    .child(theme::badge(
                        &format!(
                            "Offset: ({:.0}, {:.0})",
                            live_metrics.offset.x, live_metrics.offset.y
                        ),
                        theme::ACCENT,
                    ))
                    .child(theme::badge(
                        &format!(
                            "Viewport: {:.0}×{:.0}",
                            live_metrics.viewport_size[0], live_metrics.viewport_size[1]
                        ),
                        theme::INFO,
                    ))
                    .child(theme::badge(
                        &format!(
                            "Content: {:.0}×{:.0}",
                            live_metrics.content_size[0], live_metrics.content_size[1]
                        ),
                        theme::PURPLE,
                    ))
                    .child(
                        Text::new(format!("max_y: {:.0}px", live_max.y))
                            .style(theme::mono_style()),
                    ),
            );

        theme::sub_card(
            "4. ScrollView & ScrollState — Horizontal, 2D Both & Programmatic Vertical",
            column()
                .gap(14.0)
                .cross_align(CrossAlign::Stretch)
                .child(horiz_block)
                .child(canvas_block)
                .child(vert_block),
        )
    }

    fn build_key_sub_card(&self, events: &EventSender<InteractMsg>) -> impl View {
        let (presence, reason_label, focus_visible) = match self.key_focus {
            Some(fc) => (fc.presence, focus_reason_name(fc.reason), fc.is_focus_visible()),
            None => (Presence::None, "None", false),
        };
        let presence_color = match presence {
            Presence::Direct => theme::SUCCESS,
            Presence::Descendant => theme::WARNING,
            Presence::None => theme::BG_SURFACE_ALT,
        };

        let send_preview = events.map(|(delta, entry)| InteractMsg::KeyPreviewShortcut {
            delta,
            entry,
        });
        let send_down = events.map(InteractMsg::KeyLogEvent);
        let send_up = events.map(InteractMsg::KeyLogEvent);

        let mut log_col = column().gap(3.0).cross_align(CrossAlign::Stretch);
        if self.key_log.is_empty() {
            log_col = log_col.child(
                Text::new("No key events yet — click or Tab into this card and press keys.")
                    .style(theme::mono_style())
                    .color(theme::TEXT_MUTED),
            );
        } else {
            for (idx, line) in self.key_log.iter().enumerate() {
                log_col = log_col.child(
                    Text::new(format!("{}. {line}", idx + 1))
                        .style(theme::mono_style())
                        .color(if idx == 0 {
                            theme::TEXT_PRIMARY
                        } else {
                            theme::TEXT_SECONDARY
                        }),
                );
            }
        }

        let key_inner = column()
            .gap(10.0)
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
                            .child(theme::badge(
                                &format!("Focus: {}", presence_name(presence)),
                                presence_color,
                            ))
                            .child(theme::badge(
                                &format!("Reason: {reason_label}"),
                                theme::INFO,
                            ))
                            .child(theme::badge(
                                &format!(
                                    "focus_visible: {}",
                                    if focus_visible { "true" } else { "false" }
                                ),
                                if focus_visible {
                                    theme::CYAN
                                } else {
                                    theme::BG_SURFACE_ALT
                                },
                            )),
                    )
                    .child(
                        row()
                            .gap(6.0)
                            .cross_align(CrossAlign::Center)
                            .child(theme::badge(
                                &format!("Counter: {}", self.key_counter),
                                theme::ACCENT,
                            ))
                            // Inner focusable child lets users observe Presence::Descendant!
                            .child(theme::pill_button(
                                "Reset Counter",
                                false,
                                events.emit_any(InteractMsg::ResetKeyCounter),
                            )),
                    ),
            )
            .child(
                row()
                    .gap(8.0)
                    .cross_align(CrossAlign::Center)
                    .child(
                        Text::new(
                            "Preview shortcuts (capture phase): ArrowUp (+1), ArrowDown (-1), Space (+10). Focus Reset button to see Presence::Descendant.",
                        )
                        .style(theme::caption_style()),
                    ),
            )
            .child(
                row()
                    .gap(6.0)
                    .cross_align(CrossAlign::Center)
                    .child(
                        Text::new("Modifiers:")
                            .style(theme::caption_style())
                            .wrap(TextWrap::NoWrap),
                    )
                    .child(theme::badge(
                        "Ctrl",
                        if self.key_modifiers.ctrl() {
                            theme::ACCENT
                        } else {
                            theme::BG_SURFACE_ALT
                        },
                    ))
                    .child(theme::badge(
                        "Shift",
                        if self.key_modifiers.shift() {
                            theme::ACCENT
                        } else {
                            theme::BG_SURFACE_ALT
                        },
                    ))
                    .child(theme::badge(
                        "Alt",
                        if self.key_modifiers.alt() {
                            theme::ACCENT
                        } else {
                            theme::BG_SURFACE_ALT
                        },
                    ))
                    .child(theme::badge(
                        "Meta",
                        if self.key_modifiers.meta() {
                            theme::ACCENT
                        } else {
                            theme::BG_SURFACE_ALT
                        },
                    )),
            )
            .child(
                log_col.padding_all(10.0).surface(
                    ShapeStyle::rounded(6.0)
                        .fill(theme::BG_WELL)
                        .stroke(1.0, theme::BORDER_SUBTLE),
                ),
            )
            .padding_all(12.0);

        let key_card = key_inner
            .width(Length::FULL)
            .key_area()
            .focus_policy(FocusPolicy::TabStop)
            .visual(|s: KeyState| {
                let bg = if s.disabled {
                    theme::BG_WELL
                } else if s.focused {
                    theme::BG_SURFACE_ALT
                } else {
                    theme::BG_CARD
                };
                let (bw, border) = if s.focus_visible {
                    (2.5, theme::CYAN)
                } else if s.focused {
                    (2.0, theme::ACCENT)
                } else {
                    (1.0, theme::BORDER_SUBTLE)
                };
                ShapeStyle::rounded(8.0).fill(bg).stroke(bw, border)
            })
            .on_preview_key_down(move |key: &KeyInput| match key.logical_key() {
                Key::Named(NamedKey::ArrowUp) => {
                    send_preview((1, format!("PREVIEW ArrowUp -> counter +1 ({})", format_mods(key.modifiers()))));
                    Propagation::Stop
                }
                Key::Named(NamedKey::ArrowDown) => {
                    send_preview((-1, format!("PREVIEW ArrowDown -> counter -1 ({})", format_mods(key.modifiers()))));
                    Propagation::Stop
                }
                Key::Character(text) if text == " " => {
                    send_preview((10, format!("PREVIEW Space -> counter +10 ({})", format_mods(key.modifiers()))));
                    Propagation::Stop
                }
                _ => Propagation::Continue,
            })
            .on_key_down(move |key: &KeyInput| {
                let repeat = if key.is_repeat() { " [repeat]" } else { "" };
                send_down(format!(
                    "DOWN {} ({}){repeat}",
                    format_key(key.logical_key()),
                    format_mods(key.modifiers())
                ));
                Propagation::Continue
            })
            .on_key_up(move |key: &KeyInput| {
                send_up(format!(
                    "UP   {} ({})",
                    format_key(key.logical_key()),
                    format_mods(key.modifiers())
                ));
                Propagation::Continue
            })
            .on_modifiers_change(events.map(InteractMsg::KeyModifiersChanged))
            .on_focus_change(events.map(InteractMsg::KeyFocusChanged));

        theme::sub_card(
            "5. KeyArea — .visual(KeyState), Preview Shortcuts & Event Log",
            key_card,
        )
    }
}

impl Component for InteractSection {
    type Message = InteractMsg;

    fn update(
        &mut self,
        message: Self::Message,
        _ctx: &ModelContext<'_>,
        _events: &EventSender<Self::Message>,
    ) {
        match message {
            InteractMsg::TogglePrimaryDisabled => {
                self.btn_disabled = !self.btn_disabled;
            }
            InteractMsg::PrimaryClicked => {
                self.btn_clicks = self.btn_clicks.saturating_add(1);
            }
            InteractMsg::PrimaryLongPressed => {
                self.btn_long_presses = self.btn_long_presses.saturating_add(1);
            }
            InteractMsg::CircleClicked => {
                self.circle_clicks = self.circle_clicks.saturating_add(1);
            }
            InteractMsg::OuterCardClicked => {
                self.outer_card_clicks = self.outer_card_clicks.saturating_add(1);
            }
            InteractMsg::InnerPinClicked => {
                self.inner_pin_clicks = self.inner_pin_clicks.saturating_add(1);
                self.inner_pinned = !self.inner_pinned;
            }
            InteractMsg::HoverChanged(presence) => {
                if !self.hover_presence.is_within() && presence.is_within() {
                    self.hover_entries = self.hover_entries.saturating_add(1);
                }
                if !presence.is_within() {
                    self.hover_pointer = None;
                }
                self.hover_presence = presence;
            }
            InteractMsg::HoverPointerMoved(pos) => {
                self.hover_pointer = Some(pos);
            }
            InteractMsg::ClipClicked => {
                self.clip_selected = !self.clip_selected;
                self.clip_clicks = self.clip_clicks.saturating_add(1);
                self.last_timeline_event = Some(format!(
                    "Clip clicked (selected = {}) — drag stayed under 4px threshold",
                    self.clip_selected
                ));
            }
            InteractMsg::ClipMuteToggled => {
                self.clip_muted = !self.clip_muted;
                self.clip_mute_clicks = self.clip_mute_clicks.saturating_add(1);
                self.last_timeline_event = Some(format!(
                    "Inner Mute clicked (muted = {}) — stopped before DragArea & outer ClickArea",
                    self.clip_muted
                ));
            }
            InteractMsg::ClipDragStart => {
                self.clip_drag_origin_x = self.clip_x();
                self.clip_dragging = true;
                self.clip_drags = self.clip_drags.saturating_add(1);
                self.last_timeline_event = Some(String::from(
                    "Drag started (>4px) — upgraded Shared -> Exclusive capture, canceling click",
                ));
            }
            InteractMsg::ClipDragMove(ev) => {
                let next_x = (self.clip_drag_origin_x + ev.total_delta[0]).clamp(0.0, CLIP_MAX_X);
                self.clip_x = Some(next_x);
            }
            InteractMsg::ClipDragEnd(ev) => {
                let next_x = (self.clip_drag_origin_x + ev.total_delta[0]).clamp(0.0, CLIP_MAX_X);
                self.clip_x = Some(next_x);
                self.clip_dragging = false;
                self.last_timeline_event = Some(format!(
                    "Drag ended at X={next_x:.1}px (total dx={:+.1}px)",
                    ev.total_delta[0]
                ));
            }
            InteractMsg::ClipDragCancel => {
                self.clip_dragging = false;
                self.last_timeline_event = Some(String::from("Drag canceled"));
            }
            InteractMsg::ResetClip => {
                self.clip_x = Some(DEFAULT_CLIP_X);
                self.clip_dragging = false;
                self.clip_selected = false;
                self.clip_muted = false;
                self.last_timeline_event = Some(String::from("Clip reset to default position"));
            }
            InteractMsg::SliderDrag(x) => {
                let pct = ((x / SLIDER_WIDTH) * 100.0).clamp(0.0, 100.0);
                self.slider_value = Some(pct);
            }
            InteractMsg::SetSlider(val) => {
                self.slider_value = Some(val.clamp(0.0, 100.0));
            }
            InteractMsg::PadDrag([x, y]) => {
                self.pad_pos = Some([x.clamp(0.0, PAD_WIDTH), y.clamp(0.0, PAD_HEIGHT)]);
            }
            InteractMsg::ResetPad => {
                self.pad_pos = Some([PAD_WIDTH * 0.5, PAD_HEIGHT * 0.5]);
            }
            InteractMsg::HorizScrolled(metrics) => {
                self.horiz_metrics = metrics;
            }
            InteractMsg::CanvasScrolled(metrics) => {
                self.canvas_metrics = metrics;
            }
            InteractMsg::VertScrolled(metrics) => {
                self.vert_metrics = metrics;
            }
            InteractMsg::ScrollVertTop => {
                self.vert_scroll.set_offset(ScrollOffset::ZERO);
                self.vert_metrics = self.vert_scroll.metrics();
            }
            InteractMsg::ScrollVertMiddle => {
                let max_y = self.vert_scroll.metrics().max_offset().y;
                let target_y = if max_y > 0.0 { max_y * 0.5 } else { 400.0 };
                self.vert_scroll.set_offset(ScrollOffset::new(0.0, target_y));
                self.vert_metrics = self.vert_scroll.metrics();
            }
            InteractMsg::ScrollVertBottom => {
                let max_y = self.vert_scroll.metrics().max_offset().y;
                let target_y = if max_y > 0.0 { max_y } else { 10_000.0 };
                self.vert_scroll.set_offset(ScrollOffset::new(0.0, target_y));
                self.vert_metrics = self.vert_scroll.metrics();
            }
            InteractMsg::ScrollVertBy(dy) => {
                self.vert_scroll.scroll_by(0.0, dy);
                self.vert_metrics = self.vert_scroll.metrics();
            }
            InteractMsg::KeyFocusChanged(fc) => {
                self.key_focus = Some(fc);
            }
            InteractMsg::KeyModifiersChanged(mods) => {
                self.key_modifiers = mods;
            }
            InteractMsg::KeyPreviewShortcut { delta, entry } => {
                self.key_counter = self.key_counter.saturating_add(delta);
                self.push_key_log(entry);
            }
            InteractMsg::KeyLogEvent(entry) => {
                self.push_key_log(entry);
            }
            InteractMsg::ResetKeyCounter => {
                self.key_counter = 0;
                self.push_key_log(String::from("Counter reset via inner button"));
            }
        }
    }

    fn view(
        &mut self,
        _ctx: &ModelContext<'_>,
        events: EventSender<Self::Message>,
    ) -> impl View {
        let body = column()
            .gap(16.0)
            .cross_align(CrossAlign::Stretch)
            .child(self.build_click_sub_card(&events))
            .child(self.build_hover_sub_card(&events))
            .child(self.build_drag_sub_card(&events))
            .child(self.build_scroll_sub_card(&events))
            .child(self.build_key_sub_card(&events));

        theme::section_card(
            "3. Interactive Primitives",
            "ClickArea, HoverArea, DragArea, ScrollView + ScrollState, KeyArea, .visual(state), .clip(bool), FunctionExt & EventSenderExt",
            body,
        )
    }
}

fn presence_name(presence: Presence) -> &'static str {
    match presence {
        Presence::None => "None",
        Presence::Descendant => "Descendant",
        Presence::Direct => "Direct",
    }
}

fn focus_reason_name(reason: FocusReason) -> &'static str {
    match reason {
        FocusReason::Pointer => "Pointer",
        FocusReason::Keyboard => "Keyboard",
        FocusReason::Programmatic => "Programmatic",
    }
}

fn format_key(key: &Key) -> String {
    match key {
        Key::Character(s) if s == " " => String::from("Space"),
        Key::Character(s) => format!("'{s}'"),
        Key::Named(named) => format!("{named:?}"),
    }
}

fn format_mods(mods: Modifiers) -> String {
    let mut parts = Vec::new();
    if mods.ctrl() {
        parts.push("Ctrl");
    }
    if mods.shift() {
        parts.push("Shift");
    }
    if mods.alt() {
        parts.push("Alt");
    }
    if mods.meta() {
        parts.push("Meta");
    }
    if parts.is_empty() {
        String::from("no mods")
    } else {
        parts.join("+")
    }
}
