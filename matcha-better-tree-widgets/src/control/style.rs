//! Shared control color palette, typography presets, and internal interaction/paint helpers.
//!
//! [`ControlPalette`] provides a single cohesive source of truth for dark and light control
//! surfaces, borders, text, accent/danger states, and focus rings so every widget in
//! [`crate::control`] shares consistent visual contrast without duplicating color constants.

use std::sync::{Arc, Mutex, PoisonError};

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::Bounds;
use matcha_better_tree::widget::{
    CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, FocusReason, InputEffect, MouseRay, Paint,
    PointerCapture, PollEffect, Presence, Propagation, WidgetEvent, WidgetPhase,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};
use nalgebra::{Matrix4, Vector3};
use render_interface::Vertex;

use crate::function::ClickState;
use crate::model::resources::{mesh_from_triangles, solid_texture};
use crate::model::{
    Color, FontFamily, FontWeight, LineHeight, PaintSink, TextEngine, TextStyle, Visual,
};

/// A label may mount before the text engine exists. Its first measurement
/// establishes the baseline without scheduling an extra layout.
pub(super) struct LabelFontVersion(Mutex<Option<(u64, u64)>>);

impl LabelFontVersion {
    pub fn new(ctx: &Context<'_>) -> Self {
        let version = ctx.resource::<TextEngine>().map(|engine| engine.version());
        Self(Mutex::new(version))
    }

    pub fn for_measure(&self, ctx: &mut Context<'_>) -> Arc<TextEngine> {
        let engine = ctx.get_or_init_resource(TextEngine::new);
        let mut version = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        version.get_or_insert_with(|| engine.version());
        engine
    }

    pub fn changed(&mut self, ctx: &Context<'_>) -> bool {
        let Some(engine) = ctx.resource::<TextEngine>() else {
            return false;
        };
        let current = engine.version();
        let version = self.0.get_mut().unwrap_or_else(PoisonError::into_inner);
        version.replace(current).is_some_and(|old| old != current)
    }

    pub fn poll(&mut self, phase: WidgetPhase, ctx: &Context<'_>) -> PollEffect {
        let mut effect = phase.default_effect();
        if self.changed(ctx) {
            match &mut effect {
                PollEffect::Keep { dirty, .. } | PollEffect::Enter { dirty, .. } => {
                    *dirty |= Dirty::LAYOUT | Dirty::RENDER;
                }
                PollEffect::FinishExit => {}
            }
        }
        effect
    }
}

/// Two segments with a miter join, shared by checkmarks and disclosure arrows.
pub(super) fn build_mitered_polyline_paint(
    [p0, p1, p2]: [[f32; 2]; 3],
    half_w: f32,
    origin: [f32; 2],
    box_size: f32,
    color: Color,
    ctx: &mut Context<'_>,
) -> Option<Paint> {
    let d1 = [p1[0] - p0[0], p1[1] - p0[1]];
    let len1 = d1[0].hypot(d1[1]);
    let d2 = [p2[0] - p1[0], p2[1] - p1[1]];
    let len2 = d2[0].hypot(d2[1]);
    if len1 <= 1e-4 || len2 <= 1e-4 {
        return None;
    }

    let t1 = [d1[0] / len1, d1[1] / len1];
    let t2 = [d2[0] / len2, d2[1] / len2];
    // Left-of-travel normals in Y-down screen space.
    let n1 = [t1[1], -t1[0]];
    let n2 = [t2[1], -t2[0]];

    let bis = [n1[0] + n2[0], n1[1] + n2[1]];
    let bis_len = bis[0].hypot(bis[1]);
    if bis_len <= 1e-4 {
        return None;
    }
    let bis_unit = [bis[0] / bis_len, bis[1] / bis_len];
    let cos_half = bis_unit[0] * n1[0] + bis_unit[1] * n1[1];
    if cos_half.abs() <= 1e-4 {
        return None;
    }
    let miter = half_w / cos_half;

    let pts = [
        [p0[0] + n1[0] * half_w, p0[1] + n1[1] * half_w],
        [p0[0] - n1[0] * half_w, p0[1] - n1[1] * half_w],
        [p1[0] + bis_unit[0] * miter, p1[1] + bis_unit[1] * miter],
        [p1[0] - bis_unit[0] * miter, p1[1] - bis_unit[1] * miter],
        [p2[0] + n2[0] * half_w, p2[1] + n2[1] * half_w],
        [p2[0] - n2[0] * half_w, p2[1] - n2[1] * half_w],
    ];

    let vertices: Vec<Vertex> = pts
        .into_iter()
        .map(|[x, y]| Vertex {
            position: [x, y, 0.0],
            uv: [0.5, 0.5],
        })
        .collect();
    // Strictly clockwise in Y-down, sharing the miter diagonal (2, 3) with zero overlap.
    let indices = vec![0, 2, 3, 0, 3, 1, 2, 4, 5, 2, 5, 3];
    let mesh = mesh_from_triangles(
        vertices,
        indices,
        Some([
            [origin[0], origin[1], 0.0],
            [origin[0] + box_size, origin[1] + box_size, 0.0],
        ]),
        true,
    )?;

    Some(Paint {
        mesh,
        texture: solid_texture(color, ctx),
        transform: Matrix4::identity(),
        opacity: 1.0,
        mask: None,
        reads_backdrop: false,
    })
}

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
    let mut sub = Draw::default();
    visual.paint(size, ctx, &mut PaintSink::new(&mut sub));
    if offset[0] != 0.0 || offset[1] != 0.0 {
        let translation = Matrix4::new_translation(&Vector3::new(offset[0], offset[1], 0.0));
        for paint in &mut sub.color {
            paint.transform = translation * paint.transform;
        }
    }
    out.color.extend(sub.color);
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

/// Shared retained press, hover, focus, and keyboard (`Enter`/`Space`) state machine for
/// action and toggle controls ([`super::Button`], [`super::Checkbox`], [`super::Switch`]).
#[derive(Debug, Default)]
pub(crate) struct PressableState {
    disabled: bool,
    hover_presence: Presence,
    press_count: Option<u32>,
    pointer_inside_while_pressed: bool,
    focus_presence: Presence,
    focus_reason: Option<FocusReason>,
    space_pressed: bool,
}

impl PressableState {
    /// Creates a new state machine with the given initial `disabled` flag.
    #[must_use]
    pub(crate) fn new(disabled: bool) -> Self {
        Self {
            disabled,
            ..Self::default()
        }
    }

    /// Computes the current [`ClickState`] snapshot for visual styling.
    #[must_use]
    pub(crate) fn click_state(&self) -> ClickState {
        if self.disabled {
            return ClickState {
                hovered: false,
                pressed: false,
                focused: false,
                focus_visible: false,
                disabled: true,
            };
        }
        let focused = self.focus_presence.is_within();
        ClickState {
            hovered: self.hover_presence.is_within(),
            pressed: self.space_pressed
                || (self.press_count.is_some() && self.pointer_inside_while_pressed),
            focused,
            focus_visible: focused && matches!(self.focus_reason, Some(FocusReason::Keyboard)),
            disabled: false,
        }
    }

    /// Updates `disabled`, clearing active press state when transitioning to disabled.
    pub(crate) fn set_disabled(&mut self, disabled: bool) -> Dirty {
        let prev = self.click_state();
        if !self.disabled && disabled {
            self.press_count = None;
            self.pointer_inside_while_pressed = false;
            self.space_pressed = false;
        }
        self.disabled = disabled;
        if self.click_state() != prev {
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }

    /// Returns [`FocusPolicy::TabStop`] while enabled and [`FocusPolicy::None`] when disabled.
    #[must_use]
    pub(crate) fn focus_policy(&self) -> FocusPolicy {
        if self.disabled {
            FocusPolicy::None
        } else {
            FocusPolicy::TabStop
        }
    }

    /// Returns [`CursorIcon::Pointer`] while enabled and `None` when disabled.
    #[must_use]
    pub(crate) fn cursor(&self) -> Option<CursorIcon> {
        if self.disabled {
            None
        } else {
            Some(CursorIcon::Pointer)
        }
    }

    /// Handles framework hover, focus, and pointer-capture-loss notifications.
    pub(crate) fn handle_notify(&mut self, event: WidgetEvent) -> Dirty {
        let prev = self.click_state();
        match event {
            WidgetEvent::HoverChanged(presence) => {
                self.hover_presence = presence;
            }
            WidgetEvent::ActiveChanged(_) => {}
            WidgetEvent::FocusChanged { presence, reason } => {
                self.focus_presence = presence;
                self.focus_reason = if presence.is_within() {
                    Some(reason)
                } else {
                    None
                };
                if !presence.is_direct() {
                    self.space_pressed = false;
                }
            }
            WidgetEvent::CaptureLost => {
                self.press_count = None;
                self.pointer_inside_while_pressed = false;
            }
        }
        if self.click_state() != prev {
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }

    /// Processes pointer press/move/release and keyboard `Enter`/`Space` activation.
    pub(crate) fn handle_input(
        &mut self,
        event: &DeviceEvent,
        hit_test: impl FnOnce(MouseRay) -> bool,
        on_activate: impl FnOnce(),
    ) -> InputEffect {
        match event.event() {
            DeviceEventData::MouseInput {
                event: mouse_event, ..
            } => self.handle_mouse(event, *mouse_event, hit_test, on_activate),
            DeviceEventData::Keyboard(key) => self.handle_keyboard(key, on_activate),
            _ => InputEffect::default(),
        }
    }

    fn handle_mouse(
        &mut self,
        event: &DeviceEvent,
        mouse_event: Option<MouseInput>,
        hit_test: impl FnOnce(MouseRay) -> bool,
        on_activate: impl FnOnce(),
    ) -> InputEffect {
        let prev = self.click_state();
        match mouse_event {
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(count),
                button: MouseLogicalButton::Primary,
            }) => {
                if self.disabled || !event.mouse_ray().is_some_and(hit_test) {
                    return InputEffect::default();
                }
                self.press_count = Some(count);
                self.pointer_inside_while_pressed = true;
                InputEffect {
                    dirty: self.dirty_since(prev),
                    propagation: Propagation::Stop,
                    capture: PointerCapture::Shared,
                }
            }
            Some(MouseInput::Click {
                click_state: ElementState::LongPressed(_),
                button: MouseLogicalButton::Primary,
            }) => {
                if self.disabled || self.press_count.is_none() {
                    return InputEffect::default();
                }
                InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture: PointerCapture::Shared,
                }
            }
            Some(MouseInput::Click {
                click_state: ElementState::Released(_),
                button: MouseLogicalButton::Primary,
            }) => {
                if self.press_count.take().is_none() {
                    return InputEffect::default();
                }
                let hit = !self.disabled && event.mouse_ray().is_some_and(hit_test);
                self.pointer_inside_while_pressed = false;
                let dirty = self.dirty_since(prev);
                if hit {
                    on_activate();
                }
                InputEffect {
                    dirty,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            _ => {
                if self.press_count.is_some() && !self.disabled {
                    if matches!(mouse_event, None | Some(MouseInput::Moved { .. })) {
                        self.pointer_inside_while_pressed =
                            event.mouse_ray().is_some_and(hit_test);
                    }
                    InputEffect {
                        dirty: self.dirty_since(prev),
                        propagation: Propagation::Continue,
                        capture: PointerCapture::Shared,
                    }
                } else {
                    InputEffect::default()
                }
            }
        }
    }

    fn handle_keyboard(&mut self, key: &KeyInput, on_activate: impl FnOnce()) -> InputEffect {
        if self.disabled || !self.focus_presence.is_direct() {
            return InputEffect::default();
        }
        let prev = self.click_state();
        let no_cmd_mods = !key.ctrl_held() && !key.alt_held() && !key.super_held();
        match key.logical_key() {
            Key::Named(NamedKey::Enter) => {
                if matches!(key.state(), ElementState::Pressed(_)) && no_cmd_mods {
                    if !key.is_repeat() {
                        on_activate();
                    }
                    return InputEffect {
                        dirty: Dirty::empty(),
                        propagation: Propagation::Stop,
                        capture: PointerCapture::None,
                    };
                }
            }
            Key::Character(text) if text == " " => match key.state() {
                ElementState::Pressed(_) => {
                    if !key.is_repeat() && no_cmd_mods {
                        self.space_pressed = true;
                        return InputEffect {
                            dirty: self.dirty_since(prev),
                            propagation: Propagation::Stop,
                            capture: PointerCapture::None,
                        };
                    } else if self.space_pressed {
                        return InputEffect {
                            dirty: Dirty::empty(),
                            propagation: Propagation::Stop,
                            capture: PointerCapture::None,
                        };
                    }
                }
                ElementState::Released(_) if self.space_pressed => {
                    self.space_pressed = false;
                    let dirty = self.dirty_since(prev);
                    on_activate();
                    return InputEffect {
                        dirty,
                        propagation: Propagation::Stop,
                        capture: PointerCapture::None,
                    };
                }
                _ => {}
            },
            _ => {}
        }
        InputEffect::default()
    }

    #[inline]
    fn dirty_since(&self, prev: ClickState) -> Dirty {
        if self.click_state() != prev {
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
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
