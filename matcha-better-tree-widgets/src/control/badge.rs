//! Compact status pill and removable tag/chip control ([`Badge`], [`BadgeVariant`],
//! and [`BadgeStyle`]).
//!
//! `Badge` displays a single-line pill label styled by semantic [`BadgeVariant`]. When
//! [`Badge::on_remove`] is registered, it becomes a removable tag/chip with an interactive
//! `×` close icon button on the right, hover highlight, [`CursorIcon::Pointer`],
//! [`FocusPolicy::TabStop`], and `Enter` / `Space` / `Backspace` / `Delete` activation.

use std::f32::consts::FRAC_1_SQRT_2;
use std::fmt;
use std::sync::Arc;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, FocusReason, HitPolicy,
    InputEffect, LayoutEffect, MeasureChildren, MouseRay, Paint, PointerCapture, Presence,
    Propagation, View, Widget, WidgetEvent,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};
use nalgebra::{Matrix4, Vector3};
use render_interface::Vertex;

use crate::function::SharedCallback;
use crate::metrics::{
    EdgeInsets, sanitize_bounds, sanitize_limit, sanitize_measured, sanitize_non_negative,
    sanitize_range,
};
use crate::model::resources::{has_positive_xy, mesh_from_triangles, solid_texture};
use crate::model::text::TextContent;
use crate::model::{
    Color, CornerRadius, FontWeight, PaintSink, ShapeStyle, TextAlign, TextEngine, TextStyle,
    TextVisual, TextWrap, Visual,
};

use super::style::{
    ControlPalette, FOCUS_RING_WIDTH, caption_text_style, paint_visual_at, resolve_axis_fit,
};

const CLOSE_GAP: f32 = 4.0;
const CLOSE_BUTTON_SIZE: f32 = 14.0;
const CLOSE_HIT_SLOP: f32 = 2.0;

/// Semantic color variant for [`Badge`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum BadgeVariant {
    /// Neutral pill on resting surface (default).
    #[default]
    Neutral,
    /// Primary accent semantic pill.
    Accent,
    /// Positive / success semantic pill.
    Success,
    /// Cautionary / warning semantic pill.
    Warning,
    /// Destructive / error semantic pill.
    Danger,
    /// Informational semantic pill.
    Info,
}

/// Visual, spacing, and typography styling descriptor for [`Badge`].
#[derive(Debug, Clone, PartialEq)]
pub struct BadgeStyle {
    /// Pill background fill color.
    pub background: Color,
    /// Pill inner border width in logical pixels (default `1.0`).
    pub border_width: f32,
    /// Pill inner border color.
    pub border_color: Color,
    /// Label text and close-icon foreground color.
    pub foreground: Color,
    /// Circular highlight fill behind the `×` close button when hovered or pressed.
    pub close_hover_bg: Color,
    /// Keyboard focus-visible outline color.
    pub focus_ring_color: Color,
    /// Pill corner radii (default `CornerRadius::all(999.0)`).
    pub radius: CornerRadius,
    /// Inner pill padding (default `EdgeInsets::symmetric(8.0, 3.0)`).
    pub padding: EdgeInsets,
    /// Typography applied to the badge text (`caption_text_style` with `FontWeight::SEMI_BOLD`).
    pub text_style: TextStyle,
}

impl BadgeStyle {
    /// Derives a [`BadgeStyle`] for `variant` from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette, variant: BadgeVariant) -> Self {
        let radius = CornerRadius::all(999.0);
        let padding = EdgeInsets::symmetric(8.0, 3.0);

        let (background, border_color, foreground, close_hover_bg) = match variant {
            BadgeVariant::Neutral => (
                palette.surface,
                palette.border,
                palette.text,
                palette.surface_hover,
            ),
            BadgeVariant::Accent
            | BadgeVariant::Success
            | BadgeVariant::Warning
            | BadgeVariant::Danger
            | BadgeVariant::Info => {
                let tone = match variant {
                    BadgeVariant::Accent => palette.accent,
                    BadgeVariant::Success => palette.success,
                    BadgeVariant::Warning => palette.warning,
                    BadgeVariant::Danger => palette.danger,
                    BadgeVariant::Info => palette.info,
                    BadgeVariant::Neutral => palette.text,
                };
                (
                    palette.surface.lerp(tone, 0.18),
                    palette.surface.lerp(tone, 0.45),
                    tone.lerp(palette.text, 0.30),
                    palette.surface.lerp(tone, 0.32),
                )
            }
        };

        Self {
            background,
            border_width: 1.0,
            border_color,
            foreground,
            close_hover_bg,
            focus_ring_color: palette.focus_ring,
            radius,
            padding,
            text_style: caption_text_style(foreground).font_weight(FontWeight::SEMI_BOLD),
        }
    }
}

impl Default for BadgeStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::dark(), BadgeVariant::Neutral)
    }
}

#[derive(Debug, Clone, PartialEq)]
enum BadgeAppearance {
    Inherited(BadgeVariant),
    Palette {
        palette: ControlPalette,
        variant: BadgeVariant,
    },
    Custom(BadgeStyle),
}

impl BadgeAppearance {
    #[cfg(test)]
    #[must_use]
    fn resolve_with(&self, palette: &ControlPalette) -> BadgeStyle {
        match self {
            Self::Inherited(variant) => BadgeStyle::from_palette(palette, *variant),
            Self::Palette { palette, variant } => BadgeStyle::from_palette(palette, *variant),
            Self::Custom(style) => style.clone(),
        }
    }

    #[must_use]
    fn resolve_render(&self, ctx: &mut Context<'_>) -> BadgeStyle {
        match self {
            Self::Inherited(variant) => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                BadgeStyle::from_palette(&palette, *variant)
            }
            Self::Palette { palette, variant } => BadgeStyle::from_palette(palette, *variant),
            Self::Custom(style) => style.clone(),
        }
    }

    #[inline]
    #[must_use]
    fn padding(&self) -> EdgeInsets {
        match self {
            Self::Inherited(_) | Self::Palette { .. } => EdgeInsets::symmetric(8.0, 3.0),
            Self::Custom(style) => style.padding,
        }
    }

    #[inline]
    #[must_use]
    fn radius(&self) -> CornerRadius {
        match self {
            Self::Inherited(_) | Self::Palette { .. } => CornerRadius::all(999.0),
            Self::Custom(style) => style.radius,
        }
    }

    #[must_use]
    fn text_style(&self) -> BadgeTextStyle {
        match self {
            Self::Inherited(variant) => BadgeTextStyle::Inherited(*variant),
            Self::Palette { palette, variant } => {
                BadgeTextStyle::Explicit(BadgeStyle::from_palette(palette, *variant).text_style)
            }
            Self::Custom(style) => BadgeTextStyle::Explicit(style.text_style.clone()),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum BadgeTextStyle {
    Inherited(BadgeVariant),
    Explicit(TextStyle),
}

impl BadgeTextStyle {
    #[must_use]
    fn layout_style(&self) -> TextStyle {
        match self {
            Self::Inherited(_) => caption_text_style(Color::WHITE).font_weight(FontWeight::SEMI_BOLD),
            Self::Explicit(style) => style.clone(),
        }
    }

    #[must_use]
    fn resolve_render(&self, ctx: &mut Context<'_>) -> TextStyle {
        match self {
            Self::Inherited(variant) => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                BadgeStyle::from_palette(&palette, *variant).text_style
            }
            Self::Explicit(style) => style.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct BadgeText {
    content: String,
    style: BadgeTextStyle,
}

impl View for BadgeText {
    type ChildData = ();

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        BadgeTextWidget {
            content: self.content.clone(),
            style: self.style.clone(),
        }
    }
}

struct BadgeTextWidget {
    content: String,
    style: BadgeTextStyle,
}

impl Widget for BadgeTextWidget {
    type V = BadgeText;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let prev_layout = self.style.layout_style().color(Color::TRANSPARENT);
        let next_layout = view.style.layout_style().color(Color::TRANSPARENT);
        let layout_changed = self.content != view.content || prev_layout != next_layout;
        let render_changed = layout_changed || self.style != view.style;

        self.content = view.content.clone();
        self.style = view.style.clone();

        let mut dirty = Dirty::empty();
        if layout_changed {
            dirty |= Dirty::LAYOUT;
        }
        if render_changed {
            dirty |= Dirty::RENDER;
        }
        dirty
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::PASSTHROUGH
    }

    fn measure(
        &self,
        _constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        if self.content.is_empty() {
            return Measured::exact(Bounds::xy(0.0, 0.0));
        }
        let engine = ctx.get_or_init_resource(TextEngine::new);
        let content = TextContent::Plain(self.content.clone());
        let style = self.style.layout_style();
        let mut shaped = engine.shape_content(&content, &style, TextWrap::NoWrap);
        shaped.break_lines(None, TextAlign::Start, None);
        let [w, h] = shaped.size();
        Measured::exact(sanitize_bounds(Bounds::xy(w, h)))
    }

    fn layout(
        &mut self,
        _bounds: Bounds,
        _children: Children<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        LayoutEffect::Unchanged
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        if !has_positive_xy(bounds) || self.content.is_empty() {
            return draw;
        }
        let style = self.style.resolve_render(ctx);
        TextVisual::new(self.content.as_str())
            .style(style)
            .wrap(TextWrap::NoWrap)
            .paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        draw
    }
}

/// Compact pill badge / status label / removable chip [`View`].
///
/// Registering [`Self::on_remove`] adds a right-hand `×` close button with pointer hover
/// highlight, [`CursorIcon::Pointer`], keyboard focusability (`TabStop`), and
/// `Enter` / `Space` / `Backspace` / `Delete` removal activation.
#[derive(Clone)]
pub struct Badge {
    text: BadgeText,
    appearance: BadgeAppearance,
    on_remove: Option<SharedCallback<()>>,
    key: Option<u64>,
    label: Option<String>,
}

impl Badge {
    /// Creates a `Badge` displaying `text` with [`BadgeVariant::Neutral`], inheriting
    /// [`ControlPalette`] from the nearest ancestor [`Provide`](matcha_better_tree::provide::Provide)
    /// or falling back to dark.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        let appearance = BadgeAppearance::Inherited(BadgeVariant::Neutral);
        let text = BadgeText {
            content: text.into(),
            style: appearance.text_style(),
        };
        Self {
            text,
            appearance,
            on_remove: None,
            key: None,
            label: None,
        }
    }

    /// Selects a semantic [`BadgeVariant`], preserving any previously chosen palette.
    #[must_use]
    pub fn variant(mut self, variant: BadgeVariant) -> Self {
        self.appearance = match self.appearance {
            BadgeAppearance::Inherited(_) | BadgeAppearance::Custom(_) => {
                BadgeAppearance::Inherited(variant)
            }
            BadgeAppearance::Palette { palette, .. } => {
                BadgeAppearance::Palette { palette, variant }
            }
        };
        self.sync_text_style();
        self
    }

    /// Applies `palette`, preserving any previously chosen [`BadgeVariant`].
    #[must_use]
    pub fn palette(mut self, palette: &ControlPalette) -> Self {
        let variant = match self.appearance {
            BadgeAppearance::Inherited(variant) | BadgeAppearance::Palette { variant, .. } => {
                variant
            }
            BadgeAppearance::Custom(_) => BadgeVariant::Neutral,
        };
        self.appearance = BadgeAppearance::Palette {
            palette: *palette,
            variant,
        };
        self.sync_text_style();
        self
    }

    /// Overrides the full [`BadgeStyle`] explicitly.
    #[must_use]
    pub fn style(mut self, style: BadgeStyle) -> Self {
        self.appearance = BadgeAppearance::Custom(style);
        self.sync_text_style();
        self
    }

    /// Makes this badge a removable tag/chip with a right-hand `×` close button.
    #[must_use]
    pub fn on_remove(mut self, handler: impl Fn() + utils::MaybeSendSync + 'static) -> Self {
        self.on_remove = Some(Arc::new(move |()| handler()));
        self
    }

    /// Assigns an explicit sibling reconciliation key.
    #[must_use]
    pub fn key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }

    /// Assigns a diagnostic label for this node.
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    fn sync_text_style(&mut self) {
        self.text.style = self.appearance.text_style();
    }
}

impl fmt::Debug for Badge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Badge")
            .field("text", &self.text)
            .field("appearance", &self.appearance)
            .field("has_on_remove", &self.on_remove.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl View for Badge {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        BadgeWidget {
            appearance: self.appearance.clone(),
            on_remove: self.on_remove.clone(),
            close_hovered: false,
            press_count: None,
            pointer_inside_close_while_pressed: false,
            focus_presence: Presence::None,
            focus_reason: None,
            space_pressed: false,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.text);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BadgeVisualState {
    close_highlighted: bool,
    focus_visible: bool,
}

struct BadgeWidget {
    appearance: BadgeAppearance,
    on_remove: Option<SharedCallback<()>>,
    close_hovered: bool,
    press_count: Option<u32>,
    pointer_inside_close_while_pressed: bool,
    focus_presence: Presence,
    focus_reason: Option<FocusReason>,
    space_pressed: bool,
}

impl BadgeWidget {
    #[must_use]
    fn is_removable(&self) -> bool {
        self.on_remove.is_some()
    }

    #[must_use]
    fn visual_state(&self) -> BadgeVisualState {
        if !self.is_removable() {
            return BadgeVisualState {
                close_highlighted: false,
                focus_visible: false,
            };
        }
        let close_pressed = self.space_pressed
            || (self.press_count.is_some() && self.pointer_inside_close_while_pressed);
        let focus_visible = self.focus_presence.is_within()
            && matches!(self.focus_reason, Some(FocusReason::Keyboard));
        BadgeVisualState {
            close_highlighted: self.close_hovered || close_pressed,
            focus_visible,
        }
    }

    fn dirty_since(&self, prev: BadgeVisualState) -> Dirty {
        if self.visual_state() != prev {
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }

    #[must_use]
    fn close_button_rect(&self, bounds: Bounds) -> [f32; 4] {
        let size = CLOSE_BUTTON_SIZE.min(bounds.y).min(bounds.x).max(0.0);
        let x = (bounds.x - self.appearance.padding().right() - size).max(0.0);
        let y = ((bounds.y - size) * 0.5).max(0.0);
        [x, y, size, size]
    }

    #[must_use]
    fn hit_close_button(&self, bounds: Bounds, ray: MouseRay) -> bool {
        if !self.is_removable() || !has_positive_xy(bounds) || bounds.z < 0.0 {
            return false;
        }
        let [cx, cy, cw, ch] = self.close_button_rect(bounds);
        if cw <= 0.0 || ch <= 0.0 {
            return false;
        }
        let x0 = (cx - CLOSE_HIT_SLOP).max(0.0);
        let y0 = (cy - CLOSE_HIT_SLOP).max(0.0);
        let x1 = (cx + cw + CLOSE_HIT_SLOP).min(bounds.x);
        let y1 = (cy + ch + CLOSE_HIT_SLOP).min(bounds.y);
        ray.intersect_xy()
            .is_some_and(|[px, py]| (x0..=x1).contains(&px) && (y0..=y1).contains(&py))
    }

    #[must_use]
    fn pill_shape(&self, style: &BadgeStyle) -> ShapeStyle {
        let visual = self.visual_state();
        let mut shape = ShapeStyle::rounded_corners(style.radius).fill(style.background);
        if visual.focus_visible {
            shape = shape.stroke(FOCUS_RING_WIDTH, style.focus_ring_color);
        } else {
            let bw = sanitize_non_negative(style.border_width);
            if bw > 0.0 && !style.border_color.is_transparent() {
                shape = shape.stroke(bw, style.border_color);
            }
        }
        shape
    }

    fn handle_mouse(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        mouse_event: Option<MouseInput>,
    ) -> InputEffect {
        let prev = self.visual_state();
        match mouse_event {
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(count),
                button: MouseLogicalButton::Primary,
            }) => {
                if !event
                    .mouse_ray()
                    .is_some_and(|ray| self.hit_close_button(bounds, ray))
                {
                    return InputEffect::default();
                }
                self.press_count = Some(count);
                self.pointer_inside_close_while_pressed = true;
                self.close_hovered = true;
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
                if self.press_count.is_none() {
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
                let hit = event
                    .mouse_ray()
                    .is_some_and(|ray| self.hit_close_button(bounds, ray));
                self.pointer_inside_close_while_pressed = false;
                self.close_hovered = hit;
                let dirty = self.dirty_since(prev);
                if hit && let Some(cb) = &self.on_remove {
                    cb(());
                }
                InputEffect {
                    dirty,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            _ => {
                if matches!(mouse_event, None | Some(MouseInput::Moved { .. })) {
                    let over = event
                        .mouse_ray()
                        .is_some_and(|ray| self.hit_close_button(bounds, ray));
                    self.close_hovered = over;
                    if self.press_count.is_some() {
                        self.pointer_inside_close_while_pressed = over;
                    }
                }
                let capture = if self.press_count.is_some() {
                    PointerCapture::Shared
                } else {
                    PointerCapture::None
                };
                InputEffect {
                    dirty: self.dirty_since(prev),
                    propagation: Propagation::Continue,
                    capture,
                }
            }
        }
    }

    fn handle_keyboard(&mut self, key: &KeyInput) -> InputEffect {
        if !self.is_removable() || !self.focus_presence.is_direct() {
            return InputEffect::default();
        }
        // Always let modified global shortcuts pass through.
        if key.ctrl_held() || key.alt_held() || key.super_held() {
            return InputEffect::default();
        }
        let prev = self.visual_state();
        match key.logical_key() {
            Key::Named(NamedKey::Enter | NamedKey::Backspace | NamedKey::Delete) => {
                if matches!(key.state(), ElementState::Pressed(_)) {
                    if !key.is_repeat()
                        && let Some(cb) = &self.on_remove
                    {
                        cb(());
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
                    if !key.is_repeat() {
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
                    if let Some(cb) = &self.on_remove {
                        cb(());
                    }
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
}

impl Widget for BadgeWidget {
    type V = Badge;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let was_removable = self.is_removable();
        let now_removable = view.on_remove.is_some();

        let layout_changed =
            self.appearance.padding() != view.appearance.padding() || was_removable != now_removable;
        let render_changed = layout_changed || self.appearance != view.appearance;

        self.appearance = view.appearance.clone();
        self.on_remove = view.on_remove.clone();

        if was_removable && !now_removable {
            self.close_hovered = false;
            self.press_count = None;
            self.pointer_inside_close_while_pressed = false;
            self.space_pressed = false;
        }

        let mut dirty = Dirty::empty();
        if layout_changed {
            dirty |= Dirty::LAYOUT;
        }
        if render_changed {
            dirty |= Dirty::RENDER;
        }
        dirty
    }

    fn input(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        _ctx: &mut Context<'_>,
    ) -> InputEffect {
        if !self.is_removable() {
            return InputEffect::default();
        }
        match event.event() {
            DeviceEventData::MouseInput {
                event: mouse_event, ..
            } => self.handle_mouse(bounds, event, *mouse_event),
            DeviceEventData::Keyboard(key) => self.handle_keyboard(key),
            _ => InputEffect::default(),
        }
    }

    fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
        let prev = self.visual_state();
        match event {
            WidgetEvent::HoverChanged(presence) => {
                if !presence.is_within() {
                    self.close_hovered = false;
                }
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
                self.pointer_inside_close_while_pressed = false;
            }
        }
        self.dirty_since(prev)
    }

    fn hit_policy(&self) -> HitPolicy {
        if self.is_removable() {
            HitPolicy::OPAQUE
        } else {
            HitPolicy::PASSTHROUGH
        }
    }

    fn focus_policy(&self) -> FocusPolicy {
        if self.is_removable() {
            FocusPolicy::TabStop
        } else {
            FocusPolicy::None
        }
    }

    fn cursor(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> Option<CursorIcon> {
        if self.hit_close_button(bounds, ray) {
            Some(CursorIcon::Pointer)
        } else {
            None
        }
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> bool {
        ShapeStyle::rounded_corners(self.appearance.radius()).hit_test(bounds, ray, ctx)
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let pad = self.appearance.padding();
        let suffix = if self.is_removable() {
            CLOSE_GAP + CLOSE_BUTTON_SIZE
        } else {
            0.0
        };
        let extra_w = pad.horizontal() + suffix;
        let [cx_min, cx_max] = sanitize_range(constraints.x);
        let child_x_min = (cx_min - extra_w).max(0.0);
        let child_x_max = if cx_max.is_finite() {
            (cx_max - extra_w).max(0.0)
        } else {
            Constraints::UNBOUNDED
        };
        let inner_y_max = if constraints.y[1].is_finite() {
            (sanitize_limit(constraints.y[1]) - pad.vertical()).max(0.0)
        } else {
            Constraints::UNBOUNDED
        };
        let child_constraints = Constraints::new(
            [child_x_min.min(child_x_max), child_x_max],
            [0.0, inner_y_max],
            constraints.z,
        );

        let mut text_m = None;
        children.for_each(|_, mut child| {
            let m = child.measure(child_constraints, ctx);
            if text_m.is_none() {
                text_m = Some(m);
            }
        });
        let tm = text_m.unwrap_or_default();

        let min_content_h = if self.is_removable() {
            CLOSE_BUTTON_SIZE
        } else {
            0.0
        };
        let max_x = if tm.max.x.is_finite() {
            extra_w + tm.max.x
        } else {
            Constraints::UNBOUNDED
        };
        let h_min = pad.vertical() + tm.min.y.max(min_content_h);
        let h_pref = pad.vertical() + tm.preferred.y.max(min_content_h);
        let h_max = if tm.max.y.is_finite() {
            pad.vertical() + tm.max.y.max(min_content_h)
        } else {
            h_pref
        };

        sanitize_measured(
            Bounds::new(extra_w + tm.min.x, h_min, tm.min.z),
            Bounds::new(extra_w + tm.preferred.x, h_pref, tm.preferred.z),
            Bounds::new(max_x, h_max, tm.max.z),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let pad = self.appearance.padding();
        let suffix = if self.is_removable() {
            CLOSE_GAP + CLOSE_BUTTON_SIZE
        } else {
            0.0
        };
        let avail_w = (bounds.x - pad.horizontal() - suffix).max(0.0);
        let avail_h = (bounds.y - pad.vertical()).max(0.0);
        let child_constraints = Constraints::new(
            [0.0, avail_w],
            [0.0, avail_h],
            [0.0, bounds.z.max(0.0)],
        );

        children.for_each(|_, mut child| {
            let tm = child.measure(child_constraints, ctx);
            let tw = resolve_axis_fit(avail_w, tm.min.x, tm.max.x);
            let th = resolve_axis_fit(avail_h, tm.min.y, tm.max.y);
            let ox = if self.is_removable() {
                pad.left()
            } else {
                pad.left() + ((avail_w - tw) * 0.5).max(0.0)
            };
            let oy = pad.top() + ((avail_h - th) * 0.5).max(0.0);
            child.layout(
                Position {
                    bounds: Bounds::new(tw, th, tm.preferred.z),
                    affine: Matrix4::new_translation(&Vector3::new(ox, oy, 0.0)),
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        if !has_positive_xy(bounds) {
            return draw;
        }

        let style = self.appearance.resolve_render(ctx);
        self.pill_shape(&style)
            .paint(bounds, ctx, &mut PaintSink::new(&mut draw));

        if self.is_removable() {
            let [cx, cy, cw, ch] = self.close_button_rect(bounds);
            if cw > 0.0 && ch > 0.0 {
                if self.visual_state().close_highlighted
                    && !style.close_hover_bg.is_transparent()
                {
                    let hover_circle = ShapeStyle::circle().fill(style.close_hover_bg);
                    paint_visual_at(&hover_circle, Bounds::xy(cw, ch), [cx, cy], ctx, &mut draw);
                }

                if !style.foreground.is_transparent() {
                    let center = [cx + cw * 0.5, cy + ch * 0.5];
                    let arm = cw.min(ch) * 0.30;
                    let half_stroke = (cw.min(ch) * 0.075).clamp(0.6, 1.4);
                    if let Some(paint) =
                        build_close_cross_paint(center, arm, half_stroke, style.foreground, ctx)
                    {
                        draw.color.push(paint);
                    }
                }
            }
        }

        draw
    }
}

/// Tessellates a crisp, strictly non-overlapping 12-vertex `×` cross centered at `center`.
fn build_close_cross_paint(
    center: [f32; 2],
    arm_half_len: f32,
    half_stroke: f32,
    color: Color,
    ctx: &mut Context<'_>,
) -> Option<Paint> {
    if !arm_half_len.is_finite()
        || !half_stroke.is_finite()
        || arm_half_len <= 0.0
        || half_stroke <= 0.0
    {
        return None;
    }
    let h = half_stroke.min(arm_half_len * 0.45);
    let r = arm_half_len.max(h * 1.5);

    // Axis-aligned `+` decomposed into 5 edge-sharing rectangles (zero overlap),
    // then rotated +45 degrees into an `×`.
    let local_pts = [
        [-h, -h], // 0: center TL
        [h, -h],  // 1: center TR
        [h, h],   // 2: center BR
        [-h, h],  // 3: center BL
        [-h, -r], // 4: top L
        [h, -r],  // 5: top R
        [r, -h],  // 6: right T
        [r, h],   // 7: right B
        [h, r],   // 8: bottom R
        [-h, r],  // 9: bottom L
        [-r, h],  // 10: left B
        [-r, -h], // 11: left T
    ];

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    let vertices: Vec<Vertex> = local_pts
        .into_iter()
        .map(|[lx, ly]| {
            let x = center[0] + (lx - ly) * FRAC_1_SQRT_2;
            let y = center[1] + (lx + ly) * FRAC_1_SQRT_2;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
            Vertex {
                position: [x, y, 0.0],
                uv: [0.5, 0.5],
            }
        })
        .collect();

    let indices = vec![
        0, 1, 2, 0, 2, 3, // center square
        4, 5, 1, 4, 1, 0, // top arm
        1, 6, 7, 1, 7, 2, // right arm
        3, 2, 8, 3, 8, 9, // bottom arm
        11, 0, 3, 11, 3, 10, // left arm
    ];

    let mesh = mesh_from_triangles(
        vertices,
        indices,
        Some([[min_x, min_y, 0.0], [max_x, max_y, 0.0]]),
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::pass::{input, layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
    use matcha_window::event::device_event::{
        Code, DeviceEventData, DeviceEventState, ElementState, Key, KeyInput, KeyboardState,
        Location, Modifiers, MouseInput, NamedKey,
    };

    fn setup_tree<V: View>(view: &V, bounds: Bounds) -> (Tree, Services, FrameEnv) {
        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(view, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let _ = input::sync_input_state(&mut tree, env, &mut services);
        (tree, services, env)
    }

    fn move_to(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        pos: [f32; 2],
        env: FrameEnv,
        services: &mut Services,
    ) {
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position: pos }),
            }))
            .expect("move event");
        let _ = input::input(tree, &ev, env, services);
    }

    fn click_at(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        pos: [f32; 2],
        env: FrameEnv,
        services: &mut Services,
    ) {
        move_to(device, tree, pos, env, services);
        for state in [ElementState::Pressed(0), ElementState::Released(0)] {
            let ev = device
                .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                    dragging_from_primary: None,
                    dragging_from_secondary: None,
                    dragging_from_middle: None,
                    event: Some(MouseInput::ButtonInput {
                        state,
                        button: PhysicalMouseButton::Left,
                    }),
                }))
                .expect("click event");
            let _ = input::input(tree, &ev, env, services);
        }
    }

    fn key_event(logical_key: Key, state: ElementState, mods: Modifiers) -> DeviceEvent {
        let mut snapshot = KeyboardState::new();
        snapshot.modifiers_changed(mods);
        DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
            physical_key: Code::Unidentified,
            logical_key,
            text: None,
            location: Location::Standard,
            state,
            repeat: false,
            snapshot,
        }))
    }

    #[test]
    fn badge_variants_and_palette_order_commute() {
        let light = ControlPalette::light();
        let a = Badge::new("Beta")
            .palette(&light)
            .variant(BadgeVariant::Warning);
        let b = Badge::new("Beta")
            .variant(BadgeVariant::Warning)
            .palette(&light);
        assert_eq!(
            a.appearance.resolve_with(&ControlPalette::dark()),
            b.appearance.resolve_with(&ControlPalette::dark())
        );

        let dark = ControlPalette::dark();
        let styles: Vec<_> = [
            BadgeVariant::Neutral,
            BadgeVariant::Accent,
            BadgeVariant::Success,
            BadgeVariant::Warning,
            BadgeVariant::Danger,
            BadgeVariant::Info,
        ]
        .into_iter()
        .map(|v| BadgeStyle::from_palette(&dark, v))
        .collect();
        for style in &styles {
            assert_eq!(style.radius, CornerRadius::all(999.0));
            assert_eq!(style.padding, EdgeInsets::symmetric(8.0, 3.0));
            assert_eq!(style.text_style.weight(), FontWeight::SEMI_BOLD);
        }
        assert_ne!(styles[0].background, styles[1].background);
        assert_ne!(styles[2].background, styles[4].background);

        let labeled = Badge::new("v1.0").key(5).label("version-badge");
        assert_eq!(View::key(&labeled), Some(5));
        assert_eq!(View::label(&labeled), Some("version-badge"));
    }

    #[test]
    fn static_badge_is_non_focusable_and_renders_pill() {
        let badge = Badge::new("Stable").variant(BadgeVariant::Success);
        let (mut tree, mut services, env) = setup_tree(&badge, Bounds::xy(70.0, 22.0));

        let scene = render::render(&mut tree, env, &mut services).expect("render");
        // Fill + border + text child >= 2 objects.
        assert!(scene.phases[0].objects.len() >= 2);

        // Hovering does not switch cursor to pointer when not removable.
        let mut device = DeviceEventState::default();
        move_to(&mut device, &mut tree, [55.0, 11.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Default);
    }

    #[test]
    fn removable_badge_activates_on_close_click_hover_and_keyboard() {
        let removals = Arc::new(AtomicUsize::new(0));
        let removals_c = Arc::clone(&removals);
        let badge = Badge::new("Rust")
            .variant(BadgeVariant::Accent)
            .on_remove(move || {
                removals_c.fetch_add(1, Ordering::Relaxed);
            });

        let bounds = Bounds::xy(84.0, 24.0);
        let (mut tree, mut services, env) = setup_tree(&badge, bounds);
        let mut device = DeviceEventState::default();

        // Close button is at x = 84 - 8 - 14 = 62..76, center = (69, 12).
        let scene_rest = render::render(&mut tree, env, &mut services).expect("render rest");
        let rest_count = scene_rest.phases[0].objects.len();

        // Hovering over the close button sets Pointer cursor and adds the hover highlight circle.
        move_to(&mut device, &mut tree, [69.0, 12.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Pointer);
        let scene_hover = render::render(&mut tree, env, &mut services).expect("render hover");
        assert_eq!(scene_hover.phases[0].objects.len(), rest_count + 1);

        // Clicking on the left label area does NOT remove.
        click_at(&mut device, &mut tree, [16.0, 12.0], env, &mut services);
        assert_eq!(removals.load(Ordering::Relaxed), 0);

        // Clicking on the close button invokes on_remove once.
        click_at(&mut device, &mut tree, [69.0, 12.0], env, &mut services);
        assert_eq!(removals.load(Ordering::Relaxed), 1);

        // Tab focuses the removable chip; Enter, Space, Backspace all activate, Alt+Enter passes through.
        let tab = key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &tab, env, &mut services);

        let alt_enter = key_event(Key::Named(NamedKey::Enter), ElementState::Pressed(1), Modifiers::ALT);
        let _ = input::input(&mut tree, &alt_enter, env, &mut services);
        assert_eq!(removals.load(Ordering::Relaxed), 1);

        let enter = key_event(Key::Named(NamedKey::Enter), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &enter, env, &mut services);
        assert_eq!(removals.load(Ordering::Relaxed), 2);

        let space_down = key_event(Key::Character(" ".into()), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &space_down, env, &mut services);
        assert_eq!(removals.load(Ordering::Relaxed), 2);
        let space_up = key_event(Key::Character(" ".into()), ElementState::Released(1), Modifiers::empty());
        let _ = input::input(&mut tree, &space_up, env, &mut services);
        assert_eq!(removals.load(Ordering::Relaxed), 3);

        let backspace = key_event(
            Key::Named(NamedKey::Backspace),
            ElementState::Pressed(1),
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &backspace, env, &mut services);
        assert_eq!(removals.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn badge_inherits_palette_for_pill_and_text_switches_live_shadows_and_respects_overrides() {
        use matcha_better_tree::provide::Provide;

        let env = FrameEnv::default();
        let mut services = Services::new();
        let bounds = Bounds::xy(84.0, 24.0);

        let mut borderless = ControlPalette::light();
        borderless.border = Color::TRANSPARENT;

        // Inherited Badge with variant override updates both pill & text live Dark -> Light.
        let badge = Badge::new("Status").variant(BadgeVariant::Neutral);
        let mut tree = Tree::new();
        tree.update(&Provide::new(ControlPalette::dark(), badge.clone()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let dark_scene = render::render(&mut tree, env, &mut services).expect("dark");
        let dark_count = dark_scene.phases[0].objects.len();

        tree.update(&Provide::new(ControlPalette::light(), badge.clone()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let light_scene = render::render(&mut tree, env, &mut services).expect("light");

        // Pill background and child text texture both update on live Provide switch.
        assert_ne!(
            dark_scene.phases[0].objects[0].texture,
            light_scene.phases[0].objects[0].texture
        );
        assert_ne!(
            dark_scene.phases[0].objects.last().expect("text").texture,
            light_scene.phases[0].objects.last().expect("text").texture
        );

        // Transparent border in provided palette removes border paint object (actual color read).
        tree.update(&Provide::new(borderless, badge), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let borderless_scene = render::render(&mut tree, env, &mut services).expect("borderless");
        assert_eq!(borderless_scene.phases[0].objects.len(), dark_count - 1);

        // Subtree shadowing: outer Provide change is pruned by inner Provide.
        let shadow_badge = Badge::new("Status").variant(BadgeVariant::Neutral);
        let mut shadow_tree = Tree::new();
        shadow_tree.update(
            &Provide::new(
                ControlPalette::dark(),
                Provide::new(borderless, shadow_badge.clone()),
            ),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut shadow_tree, env, &mut services);
        layout::layout(&mut shadow_tree, bounds, env, &mut services);
        let shadow_1 = render::render(&mut shadow_tree, env, &mut services).expect("shadow 1");
        assert_eq!(shadow_1.phases[0].objects.len(), dark_count - 1);

        shadow_tree.update(
            &Provide::new(
                ControlPalette::light(),
                Provide::new(borderless, shadow_badge),
            ),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut shadow_tree, env, &mut services);
        let shadow_2 = render::render(&mut shadow_tree, env, &mut services).expect("shadow 2");
        assert_eq!(
            shadow_1.phases[0].objects[0].texture,
            shadow_2.phases[0].objects[0].texture
        );

        // Explicit .palette(&dark) ignores ancestor Provide switches (including text child).
        let explicit = Badge::new("Status")
            .variant(BadgeVariant::Neutral)
            .palette(&ControlPalette::dark());
        let mut exp_tree = Tree::new();
        exp_tree.update(
            &Provide::new(ControlPalette::dark(), explicit.clone()),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut exp_tree, env, &mut services);
        layout::layout(&mut exp_tree, bounds, env, &mut services);
        let exp_dark = render::render(&mut exp_tree, env, &mut services).expect("exp dark");
        exp_tree.update(&Provide::new(borderless, explicit), env, &mut services);
        let _ = poll::poll(&mut exp_tree, env, &mut services);
        let exp_light = render::render(&mut exp_tree, env, &mut services).expect("exp light");
        assert_eq!(exp_light.phases[0].objects.len(), dark_count);
        assert_eq!(
            exp_dark.phases[0].objects[0].texture,
            exp_light.phases[0].objects[0].texture
        );
        assert_eq!(
            exp_dark.phases[0].objects.last().expect("text").texture,
            exp_light.phases[0].objects.last().expect("text").texture
        );
    }
}
