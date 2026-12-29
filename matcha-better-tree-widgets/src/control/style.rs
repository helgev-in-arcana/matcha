//! Shared control color palette, typography presets, and internal paint helpers.
//!
//! [`ControlPalette`] provides a single cohesive source of truth for dark and light control
//! surfaces, borders, text, accent/danger states, and focus rings so every widget in
//! [`crate::control`] shares consistent visual contrast without duplicating color constants.

use std::borrow::Cow;
use std::ops::Deref;

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::Bounds;
use matcha_better_tree::widget::{Draw, Mask};
use nalgebra::{Matrix4, Vector3};

use crate::model::{Color, FontFamily, FontWeight, LineHeight, PaintSink, TextStyle, Visual};

/// Default stroke width in logical pixels for keyboard focus-visible rings.
pub(crate) const FOCUS_RING_WIDTH: f32 = 2.0;

/// Cohesive semantic color palette used to derive default control styles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ControlPalette {
    /// Resting control and elevated panel background.
    pub surface: Color,
    /// Subtle container/card background slightly recessed from [`Self::surface`].
    pub surface_subtle: Color,
    /// Hovered neutral control background.
    pub surface_hover: Color,
    /// Pressed neutral control background.
    pub surface_pressed: Color,
    /// Recessed track, checkbox well, or text input background.
    pub well: Color,
    /// Default hairline border and divider color.
    pub border: Color,
    /// Emphasized border for hovered controls and stronger boundaries.
    pub border_strong: Color,
    /// Primary high-contrast foreground text color.
    pub text: Color,
    /// Secondary muted caption, helper, and placeholder color.
    pub text_muted: Color,
    /// High-contrast foreground rendered over [`Self::accent`] and [`Self::danger`].
    pub text_on_accent: Color,
    /// Primary interactive accent color.
    pub accent: Color,
    /// Hovered primary accent color.
    pub accent_hover: Color,
    /// Pressed primary accent color.
    pub accent_pressed: Color,
    /// Destructive action and error state color.
    pub danger: Color,
    /// Hovered destructive action color.
    pub danger_hover: Color,
    /// Pressed destructive action color.
    pub danger_pressed: Color,
    /// Positive / success semantic status color.
    pub success: Color,
    /// Caution / warning semantic status color.
    pub warning: Color,
    /// Informational semantic status color.
    pub info: Color,
    /// Keyboard focus-visible outline ring color.
    pub focus_ring: Color,
    /// Foreground color for disabled controls and labels.
    pub disabled_fg: Color,
    /// Background color for disabled controls.
    pub disabled_bg: Color,
}

impl ControlPalette {
    // Read lazily: an explicit style must not depend on inherited palette changes.
    pub(super) fn inherited(ctx: &mut Context<'_>) -> Self {
        ctx.inherited::<Self>().copied().unwrap_or_default()
    }

    /// High-contrast dark studio palette matching Matcha's default aesthetic.
    #[must_use]
    pub const fn dark() -> Self {
        Self {
            surface: Color::from_hex(0x1E_24_33),
            surface_subtle: Color::from_hex(0x17_1C_28),
            surface_hover: Color::from_hex(0x26_2E_42),
            surface_pressed: Color::from_hex(0x15_1A_26),
            well: Color::from_hex(0x10_14_1E),
            border: Color::from_hex(0x2A_32_45),
            border_strong: Color::from_hex(0x3F_4C_68),
            text: Color::from_hex(0xF1_F5_F9),
            text_muted: Color::from_hex(0x8B_98_B2),
            text_on_accent: Color::from_hex(0xFF_FF_FF),
            accent: Color::from_hex(0x25_63_EB),
            accent_hover: Color::from_hex(0x3B_82_F6),
            accent_pressed: Color::from_hex(0x1D_4E_D8),
            danger: Color::from_hex(0xDC_26_26),
            danger_hover: Color::from_hex(0xEF_44_44),
            danger_pressed: Color::from_hex(0xB9_1C_1C),
            success: Color::from_hex(0x10_B9_81),
            warning: Color::from_hex(0xF5_9E_0B),
            info: Color::from_hex(0x38_BD_F8),
            focus_ring: Color::from_hex(0x60_A5_FA),
            disabled_fg: Color::from_hex(0x5A_65_7D),
            disabled_bg: Color::from_hex(0x14_19_24),
        }
    }

    /// Clean high-contrast light theme palette.
    #[must_use]
    pub const fn light() -> Self {
        Self {
            surface: Color::from_hex(0xFF_FF_FF),
            surface_subtle: Color::from_hex(0xF8_FA_FC),
            surface_hover: Color::from_hex(0xF1_F5_F9),
            surface_pressed: Color::from_hex(0xE2_E8_F0),
            well: Color::from_hex(0xF1_F5_F9),
            border: Color::from_hex(0xCB_D5_E1),
            border_strong: Color::from_hex(0x94_A3_B8),
            text: Color::from_hex(0x0F_17_2A),
            text_muted: Color::from_hex(0x47_55_69),
            text_on_accent: Color::from_hex(0xFF_FF_FF),
            accent: Color::from_hex(0x25_63_EB),
            accent_hover: Color::from_hex(0x1D_4E_D8),
            accent_pressed: Color::from_hex(0x1E_40_AF),
            danger: Color::from_hex(0xDC_26_26),
            danger_hover: Color::from_hex(0xB9_1C_1C),
            danger_pressed: Color::from_hex(0x99_1B_1B),
            success: Color::from_hex(0x05_96_69),
            warning: Color::from_hex(0xD9_77_06),
            info: Color::from_hex(0x02_84_C7),
            focus_ring: Color::from_hex(0x25_63_EB),
            disabled_fg: Color::from_hex(0x94_A3_B8),
            disabled_bg: Color::from_hex(0xF1_F5_F9),
        }
    }
}

/// Explicit styles are borrowed from the control. Only rendering an inherited
/// style subscribes the node to palette changes.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Appearance<S> {
    Inherited,
    Explicit(S),
}

impl<S: Deref> Appearance<S>
where
    S::Target: Default + Clone,
{
    fn explicit(&self) -> Option<&S::Target> {
        match self {
            Self::Inherited => None,
            Self::Explicit(style) => Some(style),
        }
    }

    pub fn layout_style(&self) -> Cow<'_, S::Target> {
        layout_style(self.explicit())
    }

    pub fn resolve(
        &self,
        ctx: &mut Context<'_>,
        from_palette: impl FnOnce(&ControlPalette) -> S::Target,
    ) -> Cow<'_, S::Target> {
        resolve_style(self.explicit(), ctx, from_palette)
    }
}

/// Use palette-independent defaults for controls whose layout ignores theme changes.
pub(super) fn layout_style<S: Default + Clone>(explicit: Option<&S>) -> Cow<'_, S> {
    explicit.map_or_else(|| Cow::Owned(S::default()), Cow::Borrowed)
}

/// Read the inherited palette only if the caller provided no override.
pub(super) fn resolve_style<'a, S: Clone>(
    explicit: Option<&'a S>,
    ctx: &mut Context<'_>,
    from_palette: impl FnOnce(&ControlPalette) -> S,
) -> Cow<'a, S> {
    match explicit {
        Some(style) => Cow::Borrowed(style),
        None => Cow::Owned(from_palette(&ControlPalette::inherited(ctx))),
    }
}

impl Default for ControlPalette {
    fn default() -> Self {
        Self::dark()
    }
}

/// Default 13.0px control body typography (`SystemUi` with `SansSerif` fallback, line-height 1.35).
#[must_use]
pub(crate) fn control_text_style(color: Color) -> TextStyle {
    TextStyle::new()
        .font_family(FontFamily::SystemUi)
        .fallback_family(FontFamily::SansSerif)
        .font_size(13.0)
        .color(color)
        .line_height(LineHeight::font_size_relative(1.35))
}

/// Default 12.5px semi-bold field label typography (`SystemUi` with `SansSerif` fallback, line-height 1.3).
#[must_use]
pub(crate) fn label_text_style(color: Color) -> TextStyle {
    TextStyle::new()
        .font_family(FontFamily::SystemUi)
        .fallback_family(FontFamily::SansSerif)
        .font_size(12.5)
        .font_weight(FontWeight::SEMI_BOLD)
        .color(color)
        .line_height(LineHeight::font_size_relative(1.3))
}

/// Default 11.5px medium caption/helper typography (`SystemUi` with `SansSerif` fallback, line-height 1.3).
#[must_use]
pub(crate) fn caption_text_style(color: Color) -> TextStyle {
    TextStyle::new()
        .font_family(FontFamily::SystemUi)
        .fallback_family(FontFamily::SansSerif)
        .font_size(11.5)
        .font_weight(FontWeight::MEDIUM)
        .color(color)
        .line_height(LineHeight::font_size_relative(1.3))
}

/// Paints `visual` sized to `size` and translated by `offset` into `out`.
pub(crate) fn paint_visual_at(
    visual: &impl Visual,
    size: Bounds,
    offset: [f32; 2],
    ctx: &mut Context<'_>,
    out: &mut Draw,
) {
    paint_visual_at_masked(visual, size, offset, None, ctx, out);
}

/// An outer mask replaces the visual's masks in the destination coordinate space.
pub(crate) fn paint_visual_at_masked(
    visual: &impl Visual,
    size: Bounds,
    offset: [f32; 2],
    mask: Option<&Mask>,
    ctx: &mut Context<'_>,
    out: &mut Draw,
) {
    let start = out.color.len();
    visual.paint(size, ctx, &mut PaintSink::new(out));
    let paints = &mut out.color[start..];
    if offset[0] != 0.0 || offset[1] != 0.0 {
        let translation = Matrix4::new_translation(&Vector3::new(offset[0], offset[1], 0.0));
        for paint in paints.iter_mut() {
            paint.transform = translation * paint.transform;
        }
    }
    if let Some(mask) = mask {
        for paint in paints {
            paint.mask = Some(mask.clone());
        }
    }
}

/// Resolves a child's single-axis fit size within `available` respecting `[min, max]`.
#[inline]
#[must_use]
pub(crate) fn resolve_axis_fit(available: f32, min: f32, max: f32) -> f32 {
    if available <= min {
        available
    } else {
        available.min(max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn relative_luminance(c: Color) -> f32 {
        let lin = c.to_premultiplied_linear_f32();
        0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    }

    fn contrast_ratio(a: Color, b: Color) -> f32 {
        let la = relative_luminance(a);
        let lb = relative_luminance(b);
        let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
        (hi + 0.05) / (lo + 0.05)
    }

    #[test]
    fn default_palette_is_dark_and_themes_have_wcag_aa_text_contrast() {
        let dark = ControlPalette::dark();
        let light = ControlPalette::light();
        assert_eq!(ControlPalette::default(), dark);
        assert_ne!(dark, light);

        // Primary and muted text meet WCAG AA (>= 4.5:1) on resting surfaces.
        for palette in [dark, light] {
            assert!(contrast_ratio(palette.text, palette.surface) >= 4.5);
            assert!(contrast_ratio(palette.text, palette.surface_subtle) >= 4.5);
            assert!(contrast_ratio(palette.text_muted, palette.surface) >= 4.5);
            assert!(contrast_ratio(palette.text_on_accent, palette.accent) >= 4.5);
            assert!(contrast_ratio(palette.text_on_accent, palette.danger) >= 4.5);
            assert!(palette.success.is_opaque());
            assert!(palette.warning.is_opaque());
            assert!(palette.info.is_opaque());
            assert!(palette.focus_ring.is_opaque());
        }

        assert_eq!(dark.success, Color::from_hex(0x10_B9_81));
        assert_eq!(dark.warning, Color::from_hex(0xF5_9E_0B));
        assert_eq!(dark.info, Color::from_hex(0x38_BD_F8));
        assert_eq!(light.success, Color::from_hex(0x05_96_69));
        assert_eq!(light.warning, Color::from_hex(0xD9_77_06));
        assert_eq!(light.info, Color::from_hex(0x02_84_C7));
    }

    #[test]
    fn typography_and_focus_border_helpers_match_contract() {
        let palette = ControlPalette::dark();

        let body = control_text_style(palette.text);
        assert_eq!(body.family(), &FontFamily::SystemUi);
        assert_eq!(body.fallback_families(), &[FontFamily::SansSerif]);
        assert_eq!(body.size(), 13.0);
        assert_eq!(body.weight(), FontWeight::NORMAL);
        assert_eq!(body.height(), LineHeight::FontSizeRelative(1.35));
        assert_eq!(body.text_color(), palette.text);

        let label = label_text_style(palette.text);
        assert_eq!(label.family(), &FontFamily::SystemUi);
        assert_eq!(label.fallback_families(), &[FontFamily::SansSerif]);
        assert_eq!(label.size(), 12.5);
        assert_eq!(label.weight(), FontWeight::SEMI_BOLD);
        assert_eq!(label.height(), LineHeight::FontSizeRelative(1.3));

        let caption = caption_text_style(palette.text_muted);
        assert_eq!(caption.family(), &FontFamily::SystemUi);
        assert_eq!(caption.fallback_families(), &[FontFamily::SansSerif]);
        assert_eq!(caption.size(), 11.5);
        assert_eq!(caption.weight(), FontWeight::MEDIUM);
        assert_eq!(caption.height(), LineHeight::FontSizeRelative(1.3));
        assert_eq!(caption.text_color(), palette.text_muted);
    }
}
