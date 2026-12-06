//! Shared dark-studio palette, typography styles, and reusable card/button/badge helpers
//! for the `matcha-better-tree-widgets` showcase example.

#![allow(dead_code)]

use matcha_better_tree::widget::View;
use matcha_better_tree_widgets::prelude::*;

// ---------------------------------------------------------------------------
// Color Palette — Dark Studio Aesthetic
// ---------------------------------------------------------------------------

/// Deep obsidian application backdrop.
pub const BG_APP: Color = Color::from_hex(0x0D_10_17);
/// Elevated header and footer chrome surface.
pub const BG_HEADER: Color = Color::from_hex(0x13_17_22);
/// Primary section card surface.
pub const BG_CARD: Color = Color::from_hex(0x17_1C_28);
/// Secondary sub-card and resting control surface.
pub const BG_SURFACE: Color = Color::from_hex(0x1E_24_33);
/// Alternate / hovered control surface.
pub const BG_SURFACE_ALT: Color = Color::from_hex(0x26_2E_42);
/// Recessed well for inputs, tracks, and preview canvases.
pub const BG_WELL: Color = Color::from_hex(0x10_14_1E);

/// Crisp hairline border for cards and dividers.
pub const BORDER_SUBTLE: Color = Color::from_hex(0x2A_32_45);
/// Emphasized border for hovered controls and active panels.
pub const BORDER_STRONG: Color = Color::from_hex(0x3F_4C_68);

/// Primary high-contrast foreground text.
pub const TEXT_PRIMARY: Color = Color::from_hex(0xF1_F5_F9);
/// Secondary descriptive text.
pub const TEXT_SECONDARY: Color = Color::from_hex(0xB4_C0_D4);
/// Muted labels, captions, and shortcut hints.
pub const TEXT_MUTED: Color = Color::from_hex(0x7B_88_A1);

/// Primary interactive accent (studio blue).
pub const ACCENT: Color = Color::from_hex(0x3B_82_F6);
/// Hovered accent state.
pub const ACCENT_HOVER: Color = Color::from_hex(0x60_A5_FA);
/// Pressed accent state.
pub const ACCENT_PRESSED: Color = Color::from_hex(0x25_63_EB);

/// Semantic status and swatch accents.
pub const SUCCESS: Color = Color::from_hex(0x05_96_69);
pub const WARNING: Color = Color::from_hex(0xF5_9E_0B);
pub const DANGER: Color = Color::from_hex(0xEF_44_44);
pub const INFO: Color = Color::from_hex(0x38_BD_F8);
pub const PURPLE: Color = Color::from_hex(0xA8_55_F7);
pub const CYAN: Color = Color::from_hex(0x06_B6_D4);

/// Dark ink color used for legible labels over bright semantic badges.
const INK_DARK: Color = Color::from_hex(0x0B_0F_17);

// ---------------------------------------------------------------------------
// Typography Styles
// ---------------------------------------------------------------------------

/// Section heading typography (20px bold).
pub fn heading_style() -> TextStyle {
    TextStyle::new()
        .font_family(FontFamily::SystemUi)
        .fallback_family(FontFamily::SansSerif)
        .font_size(20.0)
        .font_weight(FontWeight::BOLD)
        .color(TEXT_PRIMARY)
        .line_height(LineHeight::font_size_relative(1.25))
}

/// Sub-card or panel title typography (15px semi-bold).
pub fn title_style() -> TextStyle {
    TextStyle::new()
        .font_family(FontFamily::SystemUi)
        .fallback_family(FontFamily::SansSerif)
        .font_size(15.0)
        .font_weight(FontWeight::SEMI_BOLD)
        .color(TEXT_PRIMARY)
        .line_height(LineHeight::font_size_relative(1.3))
}

/// Section subtitle and lead description typography (13px secondary).
pub fn subtitle_style() -> TextStyle {
    TextStyle::new()
        .font_family(FontFamily::SystemUi)
        .fallback_family(FontFamily::SansSerif)
        .font_size(13.0)
        .font_weight(FontWeight::NORMAL)
        .color(TEXT_SECONDARY)
        .line_height(LineHeight::font_size_relative(1.4))
}

/// Standard body copy typography (13px primary).
pub fn body_style() -> TextStyle {
    TextStyle::new()
        .font_family(FontFamily::SystemUi)
        .fallback_family(FontFamily::SansSerif)
        .font_size(13.0)
        .font_weight(FontWeight::NORMAL)
        .color(TEXT_PRIMARY)
        .line_height(LineHeight::font_size_relative(1.45))
}

/// Compact caption and metadata label typography (11.5px muted).
pub fn caption_style() -> TextStyle {
    TextStyle::new()
        .font_family(FontFamily::SystemUi)
        .fallback_family(FontFamily::SansSerif)
        .font_size(11.5)
        .font_weight(FontWeight::MEDIUM)
        .color(TEXT_MUTED)
        .line_height(LineHeight::font_size_relative(1.3))
}

/// Fixed-width monospace readout and code typography (12.5px primary).
pub fn mono_style() -> TextStyle {
    TextStyle::new()
        .font_family(FontFamily::Monospace)
        .fallback_family(FontFamily::SansSerif)
        .font_size(12.5)
        .font_weight(FontWeight::NORMAL)
        .color(TEXT_PRIMARY)
        .line_height(LineHeight::font_size_relative(1.4))
}

// ---------------------------------------------------------------------------
// Reusable View Helpers
// ---------------------------------------------------------------------------

/// Top-level showcase section card with an accent bar, title, subtitle, divider, and body.
pub fn section_card(title: &str, subtitle: &str, body: impl View) -> impl View {
    let header = column()
        .gap(5.0)
        .cross_align(CrossAlign::Stretch)
        .child(
            row()
                .gap(10.0)
                .cross_align(CrossAlign::Center)
                .child(
                    Graphic::new(ShapeStyle::rounded(2.0).fill(ACCENT))
                        .sized_px(4.0, 20.0),
                )
                .child(Text::new(title).style(heading_style())),
        )
        .child(Text::new(subtitle).style(subtitle_style()));

    let divider = Graphic::new(ShapeStyle::rect().fill(BORDER_SUBTLE))
        .sized(Length::FULL, Length::px(1.0));

    column()
        .gap(16.0)
        .cross_align(CrossAlign::Stretch)
        .child(header)
        .child(divider)
        .child(body)
        .padding_all(20.0)
        .surface(
            ShapeStyle::rounded(14.0)
                .fill(BG_CARD)
                .stroke(1.0, BORDER_SUBTLE),
        )
        .width(Length::FULL)
}

/// Nested sub-panel card for grouping individual demos inside a section.
pub fn sub_card(title: &str, body: impl View) -> impl View {
    column()
        .gap(10.0)
        .cross_align(CrossAlign::Stretch)
        .child(Text::new(title).style(title_style()))
        .child(body)
        .padding_all(14.0)
        .surface(
            ShapeStyle::rounded(10.0)
                .fill(BG_SURFACE)
                .stroke(1.0, BORDER_SUBTLE),
        )
}

/// Compact rounded pill badge with automatic foreground contrast against `bg`.
pub fn badge(label: &str, bg: Color) -> impl View {
    let luma = 0.299 * bg.r() + 0.587 * bg.g() + 0.114 * bg.b();
    let fg = if bg.a() >= 0.45 && luma > 0.58 {
        INK_DARK
    } else {
        TEXT_PRIMARY
    };

    Text::new(label)
        .style(
            caption_style()
                .font_weight(FontWeight::SEMI_BOLD)
                .color(fg),
        )
        .wrap(TextWrap::NoWrap)
        .padding_xy(9.0, 3.0)
        .surface(ShapeStyle::rounded(999.0).fill(bg))
}

/// Interactive rounded pill button with hover, pressed, active, and keyboard focus-visible states.
pub fn pill_button(
    label: &str,
    active: bool,
    on_click: impl Fn(ClickEvent) + utils::MaybeSendSync + 'static,
) -> impl View {
    let text_style = if active {
        body_style()
            .font_weight(FontWeight::SEMI_BOLD)
            .color(TEXT_PRIMARY)
    } else {
        body_style()
            .font_weight(FontWeight::MEDIUM)
            .color(TEXT_SECONDARY)
    };

    Text::new(label)
        .style(text_style)
        .wrap(TextWrap::NoWrap)
        .padding_xy(14.0, 6.0)
        .click_area()
        .visual(move |state: ClickState| {
            let fill = if active {
                if state.pressed {
                    ACCENT_PRESSED
                } else if state.hovered {
                    ACCENT_HOVER
                } else {
                    ACCENT
                }
            } else if state.pressed {
                BG_WELL
            } else if state.hovered {
                BG_SURFACE_ALT
            } else {
                BG_SURFACE
            };

            let (stroke_width, stroke_color) = if state.focus_visible {
                (2.0, TEXT_PRIMARY)
            } else if active {
                (1.0, ACCENT_HOVER)
            } else if state.pressed {
                (1.0, ACCENT)
            } else if state.hovered {
                (1.0, BORDER_STRONG)
            } else {
                (1.0, BORDER_SUBTLE)
            };

            ShapeStyle::rounded(999.0)
                .fill(fill)
                .stroke(stroke_width, stroke_color)
        })
        .on_click(on_click)
}
