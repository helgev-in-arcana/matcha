//! Inline semantic status banner control ([`Alert`], [`AlertVariant`], and [`AlertStyle`]).
//!
//! `Alert` displays a tinted rounded surface with a clipped left accent stripe, a crisp
//! geometric status icon (`Info`, `Success`, `Warning`, `Danger`), an optional semi-bold
//! title, a wrapping body message, and an optional interactive top-right `×` dismiss
//! button. Its retained `Widget` stays private behind [`View::build`].

use std::f32::consts::FRAC_1_SQRT_2;
use std::fmt;
use std::sync::Arc;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, FocusReason, HitPolicy,
    InputEffect, LayoutEffect, Mask, MeasureChildren, MouseRay, Paint, PointerCapture, Presence,
    Propagation, View, Widget, WidgetEvent,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};
use nalgebra::{Matrix4, Vector3};
use render_interface::Vertex;

use crate::function::SharedCallback;
use crate::metrics::{
    EdgeInsets, sanitize_limit, sanitize_measured, sanitize_non_negative, sanitize_range,
};
use crate::model::resources::{has_positive_xy, mesh_from_triangles, solid_texture};
use crate::model::text::TextContent;
use crate::model::{
    Color, CornerRadius, PaintSink, ShapeStyle, TextAlign, TextEngine, TextStyle, TextVisual,
    TextWrap, Visual,
};

use super::style::{
    ControlPalette, FOCUS_RING_WIDTH, control_text_style, label_text_style, paint_visual_at,
};

const TITLE_SLOT_KEY: u64 = 1;
const MESSAGE_SLOT_KEY: u64 = 2;

const ICON_SIZE: f32 = 16.0;
const ICON_GAP: f32 = 10.0;
const TITLE_MESSAGE_GAP: f32 = 4.0;
const CLOSE_BUTTON_SIZE: f32 = 22.0;
const CLOSE_GAP: f32 = 8.0;

/// Semantic status variant for [`Alert`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum AlertVariant {
    /// Informational banner (default).
    #[default]
    Info,
    /// Positive / confirmation banner.
    Success,
    /// Cautionary / warning banner.
    Warning,
    /// Error / destructive banner.
    Danger,
}

/// Visual, spacing, and typography styling descriptor for [`Alert`].
#[derive(Debug, Clone, PartialEq)]
pub struct AlertStyle {
    /// Subtle semantic-tinted banner background fill color.
    pub background: Color,
    /// Outer border width in logical pixels (default `1.0`).
    pub border_width: f32,
    /// Outer border color.
    pub border_color: Color,
    /// Left semantic accent bar width in logical pixels (default `3.0`).
    pub accent_bar_width: f32,
    /// Accent stripe and status icon foreground color.
    pub accent_color: Color,
    /// Typography for the optional bold banner title.
    pub title_style: TextStyle,
    /// Typography for the wrapping message body.
    pub message_style: TextStyle,
    /// Foreground color of the optional dismiss `×` icon.
    pub close_color: Color,
    /// Hover / press background highlight behind the optional dismiss button.
    pub close_hover_bg: Color,
    /// Keyboard focus-visible outline color on the dismiss button.
    pub focus_ring_color: Color,
    /// Banner corner radii (default `CornerRadius::all(8.0)`).
    pub radius: CornerRadius,
    /// Inner content padding (default `EdgeInsets::symmetric(14.0, 12.0)`).
    pub padding: EdgeInsets,
}

impl AlertStyle {
    /// Derives an [`AlertStyle`] for `variant` from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette, variant: AlertVariant) -> Self {
        let tone = match variant {
            AlertVariant::Info => palette.info,
            AlertVariant::Success => palette.success,
            AlertVariant::Warning => palette.warning,
            AlertVariant::Danger => palette.danger,
        };
        Self {
            background: palette.surface.lerp(tone, 0.14),
            border_width: 1.0,
            border_color: palette.surface.lerp(tone, 0.35),
            accent_bar_width: 3.0,
            accent_color: tone,
            title_style: label_text_style(palette.text),
            message_style: control_text_style(palette.text),
            close_color: palette.text_muted,
            close_hover_bg: palette.surface_hover,
            focus_ring_color: palette.focus_ring,
            radius: CornerRadius::all(8.0),
            padding: EdgeInsets::symmetric(14.0, 12.0),
        }
    }
}

impl Default for AlertStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::dark(), AlertVariant::Info)
    }
}

#[derive(Debug, Clone, PartialEq)]
enum AlertAppearance {
    Inherited(AlertVariant),
    Palette {
        palette: ControlPalette,
        variant: AlertVariant,
    },
    Custom {
        style: AlertStyle,
        variant: AlertVariant,
    },
}

impl AlertAppearance {
    #[must_use]
    fn variant(&self) -> AlertVariant {
        match self {
            Self::Inherited(variant)
            | Self::Palette { variant, .. }
            | Self::Custom { variant, .. } => *variant,
        }
    }

    #[cfg(test)]
    #[must_use]
    fn resolve_with(&self, palette: &ControlPalette) -> AlertStyle {
        match self {
            Self::Inherited(variant) => AlertStyle::from_palette(palette, *variant),
            Self::Palette { palette, variant } => AlertStyle::from_palette(palette, *variant),
            Self::Custom { style, .. } => style.clone(),
        }
    }

    #[must_use]
    fn resolve_render(&self, ctx: &mut Context<'_>) -> AlertStyle {
        match self {
            Self::Inherited(variant) => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                AlertStyle::from_palette(&palette, *variant)
            }
            Self::Palette { palette, variant } => AlertStyle::from_palette(palette, *variant),
            Self::Custom { style, .. } => style.clone(),
        }
    }

    #[inline]
    #[must_use]
    fn padding(&self) -> EdgeInsets {
        match self {
            Self::Inherited(_) | Self::Palette { .. } => EdgeInsets::symmetric(14.0, 12.0),
            Self::Custom { style, .. } => style.padding,
        }
    }

    #[inline]
    #[must_use]
    fn accent_bar_width(&self) -> f32 {
        sanitize_non_negative(match self {
            Self::Inherited(_) | Self::Palette { .. } => 3.0,
            Self::Custom { style, .. } => style.accent_bar_width,
        })
    }

    #[inline]
    #[must_use]
    fn radius(&self) -> CornerRadius {
        match self {
            Self::Inherited(_) | Self::Palette { .. } => CornerRadius::all(8.0),
            Self::Custom { style, .. } => style.radius,
        }
    }

    #[must_use]
    fn text_style(&self, role: AlertTextRole) -> AlertTextStyle {
        match self {
            Self::Inherited(_) => AlertTextStyle::Inherited(role),
            Self::Palette { palette, variant } => {
                let style = AlertStyle::from_palette(palette, *variant);
                AlertTextStyle::Explicit(match role {
                    AlertTextRole::Title => style.title_style,
                    AlertTextRole::Message => style.message_style,
                })
            }
            Self::Custom { style, .. } => AlertTextStyle::Explicit(match role {
                AlertTextRole::Title => style.title_style.clone(),
                AlertTextRole::Message => style.message_style.clone(),
            }),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AlertTextRole {
    Title,
    Message,
}

#[derive(Debug, Clone, PartialEq)]
enum AlertTextStyle {
    Inherited(AlertTextRole),
    Explicit(TextStyle),
}

impl AlertTextStyle {
    #[must_use]
    fn layout_style(&self) -> TextStyle {
        match self {
            Self::Inherited(AlertTextRole::Title) => label_text_style(Color::WHITE),
            Self::Inherited(AlertTextRole::Message) => control_text_style(Color::WHITE),
            Self::Explicit(style) => style.clone(),
        }
    }

    #[must_use]
    fn resolve_render(&self, ctx: &mut Context<'_>) -> TextStyle {
        match self {
            Self::Inherited(role) => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                match role {
                    AlertTextRole::Title => label_text_style(palette.text),
                    AlertTextRole::Message => control_text_style(palette.text),
                }
            }
            Self::Explicit(style) => style.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct AlertText {
    content: String,
    style: AlertTextStyle,
    key: u64,
}

impl View for AlertText {
    type ChildData = ();

    fn key(&self) -> Option<u64> {
        Some(self.key)
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        AlertTextWidget {
            content: self.content.clone(),
            style: self.style.clone(),
        }
    }
}

struct AlertTextWidget {
    content: String,
    style: AlertTextStyle,
}

impl Widget for AlertTextWidget {
    type V = AlertText;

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
        constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        if self.content.is_empty() {
            return Measured::exact(Bounds::xy(0.0, 0.0));
        }
        let engine = ctx.get_or_init_resource(TextEngine::new);
        let content = TextContent::Plain(self.content.clone());
        let style = self.style.layout_style();
        let mut shaped = engine.shape_content(&content, &style, TextWrap::Wrap);
        let max_x = sanitize_limit(constraints.max_x());
        let hint_w = max_x.is_finite().then_some(max_x);
        shaped.break_lines(hint_w, TextAlign::Start, None);
        let [raw_w, raw_h] = shaped.size();
        let pref_w = sanitize_non_negative(raw_w);
        let pref_h = sanitize_non_negative(raw_h);
        let cw = shaped.content_widths();
        let min_x = sanitize_non_negative(cw.min).min(pref_w);
        let max_x = sanitize_non_negative(cw.max).max(pref_w);
        sanitize_measured(
            Bounds::xy(min_x, pref_h),
            Bounds::xy(pref_w, pref_h),
            Bounds::xy(max_x, pref_h),
        )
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
            .wrap(TextWrap::Wrap)
            .paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        draw
    }
}

/// Inline semantic status banner [`View`] with left accent bar, geometric status icon,
/// optional title, wrapping message, and optional dismiss button.
#[derive(Clone)]
pub struct Alert {
    title: Option<AlertText>,
    message: AlertText,
    appearance: AlertAppearance,
    on_dismiss: Option<SharedCallback<()>>,
    key: Option<u64>,
    label: Option<String>,
}

impl Alert {
    /// Creates an untitled `Alert` displaying `message` with [`AlertVariant::Info`], inheriting
    /// [`ControlPalette`] from the nearest ancestor [`Provide`](matcha_better_tree::provide::Provide)
    /// or falling back to dark.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        let appearance = AlertAppearance::Inherited(AlertVariant::Info);
        let message = AlertText {
            content: message.into(),
            style: appearance.text_style(AlertTextRole::Message),
            key: MESSAGE_SLOT_KEY,
        };
        Self {
            title: None,
            message,
            appearance,
            on_dismiss: None,
            key: None,
            label: None,
        }
    }

    /// Creates a titled `Alert` displaying `title` above `message`.
    #[must_use]
    pub fn titled(title: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(message).title(title)
    }

    /// Sets or replaces the bold heading rendered above the alert message.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(AlertText {
            content: title.into(),
            style: self.appearance.text_style(AlertTextRole::Title),
            key: TITLE_SLOT_KEY,
        });
        self
    }

    /// Selects a semantic [`AlertVariant`], preserving any previously chosen palette.
    #[must_use]
    pub fn variant(mut self, variant: AlertVariant) -> Self {
        self.appearance = match self.appearance {
            AlertAppearance::Inherited(_) | AlertAppearance::Custom { .. } => {
                AlertAppearance::Inherited(variant)
            }
            AlertAppearance::Palette { palette, .. } => {
                AlertAppearance::Palette { palette, variant }
            }
        };
        self.sync_text_styles();
        self
    }

    /// Applies `palette`, preserving any previously chosen [`AlertVariant`].
    #[must_use]
    pub fn palette(mut self, palette: &ControlPalette) -> Self {
        let variant = self.appearance.variant();
        self.appearance = AlertAppearance::Palette {
            palette: *palette,
            variant,
        };
        self.sync_text_styles();
        self
    }

    /// Overrides the full [`AlertStyle`] explicitly while keeping the current status icon variant.
    #[must_use]
    pub fn style(mut self, style: AlertStyle) -> Self {
        let variant = self.appearance.variant();
        self.appearance = AlertAppearance::Custom { style, variant };
        self.sync_text_styles();
        self
    }

    /// Adds an interactive top-right `×` dismiss button invoking `handler` when activated.
    #[must_use]
    pub fn on_dismiss(mut self, handler: impl Fn() + utils::MaybeSendSync + 'static) -> Self {
        self.on_dismiss = Some(Arc::new(move |()| handler()));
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

    fn sync_text_styles(&mut self) {
        if let Some(title) = self.title.as_mut() {
            title.style = self.appearance.text_style(AlertTextRole::Title);
        }
        self.message.style = self.appearance.text_style(AlertTextRole::Message);
    }
}

impl fmt::Debug for Alert {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Alert")
            .field("title", &self.title)
            .field("message", &self.message)
            .field("variant", &self.appearance.variant())
            .field("appearance", &self.appearance)
            .field("has_on_dismiss", &self.on_dismiss.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl View for Alert {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        AlertWidget {
            appearance: self.appearance.clone(),
            has_title: self.title.is_some(),
            on_dismiss: self.on_dismiss.clone(),
            close_hovered: false,
            press_count: None,
            pointer_inside_close_while_pressed: false,
            focus_presence: Presence::None,
            focus_reason: None,
            space_pressed: false,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        if let Some(title) = &self.title {
            children.child(title);
        }
        children.child(&self.message);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AlertVisualState {
    close_highlighted: bool,
    focus_visible: bool,
}

struct AlertWidget {
    appearance: AlertAppearance,
    has_title: bool,
    on_dismiss: Option<SharedCallback<()>>,
    close_hovered: bool,
    press_count: Option<u32>,
    pointer_inside_close_while_pressed: bool,
    focus_presence: Presence,
    focus_reason: Option<FocusReason>,
    space_pressed: bool,
}

impl AlertWidget {
    #[must_use]
    fn is_dismissible(&self) -> bool {
        self.on_dismiss.is_some()
    }

    #[must_use]
    fn accent_bar_width(&self) -> f32 {
        self.appearance.accent_bar_width()
    }

    #[must_use]
    fn content_left(&self) -> f32 {
        self.accent_bar_width() + self.appearance.padding().left() + ICON_SIZE + ICON_GAP
    }

    #[must_use]
    fn content_right(&self) -> f32 {
        self.appearance.padding().right()
            + if self.is_dismissible() {
                CLOSE_GAP + CLOSE_BUTTON_SIZE
            } else {
                0.0
            }
    }

    #[must_use]
    fn visual_state(&self) -> AlertVisualState {
        if !self.is_dismissible() {
            return AlertVisualState {
                close_highlighted: false,
                focus_visible: false,
            };
        }
        let close_pressed = self.space_pressed
            || (self.press_count.is_some() && self.pointer_inside_close_while_pressed);
        let focus_visible = self.focus_presence.is_within()
            && matches!(self.focus_reason, Some(FocusReason::Keyboard));
        AlertVisualState {
            close_highlighted: self.close_hovered || close_pressed,
            focus_visible,
        }
    }

    fn dirty_since(&self, prev: AlertVisualState) -> Dirty {
        if self.visual_state() != prev {
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }

    #[must_use]
    fn close_button_rect(&self, bounds: Bounds) -> [f32; 4] {
        let pad = self.appearance.padding();
        let size = CLOSE_BUTTON_SIZE.min(bounds.y).min(bounds.x).max(0.0);
        let x = (bounds.x - pad.right() - size).max(0.0);
        let y = if self.has_title {
            pad.top().min((bounds.y - size).max(0.0))
        } else {
            ((bounds.y - size) * 0.5).max(0.0)
        };
        [x, y, size, size]
    }

    #[must_use]
    fn hit_close_button(&self, bounds: Bounds, ray: MouseRay) -> bool {
        if !self.is_dismissible() || !has_positive_xy(bounds) || bounds.z < 0.0 {
            return false;
        }
        let [cx, cy, cw, ch] = self.close_button_rect(bounds);
        if cw <= 0.0 || ch <= 0.0 {
            return false;
        }
        ray.intersect_xy().is_some_and(|[px, py]| {
            (cx..=(cx + cw)).contains(&px) && (cy..=(cy + ch)).contains(&py)
        })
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
                if hit && let Some(cb) = &self.on_dismiss {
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
        if !self.is_dismissible() || !self.focus_presence.is_direct() {
            return InputEffect::default();
        }
        // Always let modified global shortcuts pass through.
        if key.ctrl_held() || key.alt_held() || key.super_held() {
            return InputEffect::default();
        }
        let prev = self.visual_state();
        match key.logical_key() {
            Key::Named(NamedKey::Enter) => {
                if matches!(key.state(), ElementState::Pressed(_)) {
                    if !key.is_repeat()
                        && let Some(cb) = &self.on_dismiss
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
                    if let Some(cb) = &self.on_dismiss {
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

impl Widget for AlertWidget {
    type V = Alert;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let next_has_title = view.title.is_some();
        let was_dismissible = self.is_dismissible();
        let now_dismissible = view.on_dismiss.is_some();

        let layout_changed = self.appearance.padding() != view.appearance.padding()
            || self.appearance.accent_bar_width() != view.appearance.accent_bar_width()
            || self.has_title != next_has_title
            || was_dismissible != now_dismissible;
        let render_changed = layout_changed || self.appearance != view.appearance;

        self.appearance = view.appearance.clone();
        self.has_title = next_has_title;
        self.on_dismiss = view.on_dismiss.clone();

        if was_dismissible && !now_dismissible {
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
        if !self.is_dismissible() {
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
        if self.is_dismissible() {
            HitPolicy::OPAQUE
        } else {
            HitPolicy::PASSTHROUGH
        }
    }

    fn focus_policy(&self) -> FocusPolicy {
        if self.is_dismissible() {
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
        let horizontal_chrome = self.content_left() + self.content_right();
        let [cx_min, cx_max] = sanitize_range(constraints.x);
        let text_x_min = (cx_min - horizontal_chrome).max(0.0);
        let text_x_max = if cx_max.is_finite() {
            (cx_max - horizontal_chrome).max(0.0)
        } else {
            Constraints::UNBOUNDED
        };
        // Proposal-based layout safety: measure text under UNBOUNDED height so wrapped text
        // always reports its true intrinsic height regardless of parent finite Y constraints.
        let text_constraints = Constraints::new(
            [text_x_min.min(text_x_max), text_x_max],
            [0.0, Constraints::UNBOUNDED],
            constraints.z,
        );

        let mut title_m: Option<Measured> = None;
        let mut message_m: Option<Measured> = None;
        let mut idx = 0usize;
        children.for_each(|_, mut child| {
            let m = child.measure(text_constraints, ctx);
            if self.has_title && idx == 0 {
                title_m = Some(m);
            } else if message_m.is_none() {
                message_m = Some(m);
            }
            idx += 1;
        });

        let msg = message_m.unwrap_or_default();
        let (text_min_x, text_pref_x, text_min_y, text_pref_y, z_min, z_pref, z_max) =
            if let Some(title) = title_m {
                (
                    title.min.x.max(msg.min.x),
                    title.preferred.x.max(msg.preferred.x),
                    title.min.y + TITLE_MESSAGE_GAP + msg.min.y,
                    title.preferred.y + TITLE_MESSAGE_GAP + msg.preferred.y,
                    title.min.z.max(msg.min.z),
                    title.preferred.z.max(msg.preferred.z),
                    title.max.z.max(msg.max.z),
                )
            } else {
                (
                    msg.min.x,
                    msg.preferred.x,
                    msg.min.y,
                    msg.preferred.y,
                    msg.min.z,
                    msg.preferred.z,
                    msg.max.z,
                )
            };

        let min_content_h = ICON_SIZE.max(if self.is_dismissible() {
            CLOSE_BUTTON_SIZE
        } else {
            0.0
        });
        let h_min = pad.vertical() + text_min_y.max(min_content_h);
        let h_pref = pad.vertical() + text_pref_y.max(min_content_h);
        let h_max = h_pref.max(h_min);

        sanitize_measured(
            Bounds::new(horizontal_chrome + text_min_x, h_min, z_min),
            Bounds::new(horizontal_chrome + text_pref_x, h_pref, z_pref),
            Bounds::new(Constraints::UNBOUNDED, h_max, z_max),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let pad = self.appearance.padding();
        let content_left = self.content_left();
        let text_w = (bounds.x - content_left - self.content_right()).max(0.0);
        let inner_h = (bounds.y - pad.vertical()).max(0.0);
        let text_constraints = Constraints::new(
            [0.0, text_w],
            [0.0, Constraints::UNBOUNDED],
            [0.0, bounds.z.max(0.0)],
        );

        let mut y_cursor = pad.top();
        let mut idx = 0usize;
        children.for_each(|_, mut child| {
            let cm = child.measure(text_constraints, ctx);
            let ch = cm.preferred.y;
            let oy = if !self.has_title && idx == 0 {
                pad.top() + ((inner_h - ch) * 0.5).max(0.0)
            } else {
                let y = y_cursor;
                y_cursor += ch + TITLE_MESSAGE_GAP;
                y
            };
            child.layout(
                Position {
                    bounds: Bounds::new(text_w, ch, cm.preferred.z),
                    affine: Matrix4::new_translation(&Vector3::new(content_left, oy, 0.0)),
                },
                ctx,
            );
            idx += 1;
        });

        LayoutEffect::Unchanged
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        if !has_positive_xy(bounds) {
            return draw;
        }

        let style = self.appearance.resolve_render(ctx);
        let container_shape = ShapeStyle::rounded_corners(style.radius);
        if !style.background.is_transparent() {
            container_shape
                .clone()
                .fill(style.background)
                .paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        }

        // Clipped left accent stripe hugging the container's rounded corners.
        let accent_w = self.accent_bar_width().min(bounds.x);
        if accent_w > 0.0 && !style.accent_color.is_transparent() {
            let clip = container_shape.clip_mask(bounds, ctx);
            let stripe = ShapeStyle::rect().fill(style.accent_color);
            paint_masked_visual_at(
                &stripe,
                Bounds::xy(accent_w, bounds.y),
                [0.0, 0.0],
                clip.as_ref(),
                ctx,
                &mut draw,
            );
        }

        // Outer hairline border.
        let bw = sanitize_non_negative(style.border_width);
        if bw > 0.0 && !style.border_color.is_transparent() {
            container_shape
                .stroke(bw, style.border_color)
                .paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        }

        // Geometric status icon badge.
        if !style.accent_color.is_transparent() {
            let icon_x = self.accent_bar_width() + style.padding.left();
            let icon_y = if self.has_title {
                (style.padding.top() + 1.0).min((bounds.y - ICON_SIZE).max(0.0))
            } else {
                ((bounds.y - ICON_SIZE) * 0.5).max(0.0)
            };
            paint_status_icon(
                self.appearance.variant(),
                [icon_x, icon_y],
                ICON_SIZE,
                style.accent_color,
                ctx,
                &mut draw,
            );
        }

        // Optional top-right dismiss button.
        if self.is_dismissible() {
            let [cx, cy, cw, ch] = self.close_button_rect(bounds);
            if cw > 0.0 && ch > 0.0 {
                let visual = self.visual_state();
                if visual.close_highlighted || visual.focus_visible {
                    let mut btn_shape = ShapeStyle::rounded(4.0);
                    if visual.close_highlighted && !style.close_hover_bg.is_transparent() {
                        btn_shape = btn_shape.fill(style.close_hover_bg);
                    }
                    if visual.focus_visible && !style.focus_ring_color.is_transparent() {
                        btn_shape = btn_shape.stroke(FOCUS_RING_WIDTH, style.focus_ring_color);
                    }
                    paint_visual_at(&btn_shape, Bounds::xy(cw, ch), [cx, cy], ctx, &mut draw);
                }

                if !style.close_color.is_transparent() {
                    let center = [cx + cw * 0.5, cy + ch * 0.5];
                    let arm = cw.min(ch) * 0.24;
                    let half_stroke = 0.85;
                    if let Some(paint) =
                        build_cross_paint(center, arm, half_stroke, style.close_color, ctx)
                    {
                        draw.color.push(paint);
                    }
                }
            }
        }

        draw
    }
}

fn paint_masked_visual_at(
    visual: &impl Visual,
    size: Bounds,
    offset: [f32; 2],
    mask: Option<&Mask>,
    ctx: &mut Context<'_>,
    out: &mut Draw,
) {
    let mut sub = Draw::default();
    visual.paint(size, ctx, &mut PaintSink::new(&mut sub));
    let translation = if offset[0] != 0.0 || offset[1] != 0.0 {
        Some(Matrix4::new_translation(&Vector3::new(offset[0], offset[1], 0.0)))
    } else {
        None
    };
    for paint in &mut sub.color {
        if let Some(t) = translation {
            paint.transform = t * paint.transform;
        }
        if let Some(m) = mask {
            paint.mask = Some(m.clone());
        }
    }
    out.color.extend(sub.color);
}

fn paint_status_icon(
    variant: AlertVariant,
    origin: [f32; 2],
    size: f32,
    accent: Color,
    ctx: &mut Context<'_>,
    draw: &mut Draw,
) {
    let backdrop = ShapeStyle::circle().fill(accent.with_alpha(0.18));
    paint_visual_at(&backdrop, Bounds::xy(size, size), origin, ctx, draw);

    let cx = origin[0] + size * 0.5;
    let cy = origin[1] + size * 0.5;

    match variant {
        AlertVariant::Info => {
            let dot = size * 0.14;
            let stem_w = (size * 0.125).clamp(1.5, 2.5);
            let stem_h = size * 0.34;
            paint_visual_at(
                &ShapeStyle::circle().fill(accent),
                Bounds::xy(dot, dot),
                [cx - dot * 0.5, origin[1] + size * 0.21],
                ctx,
                draw,
            );
            paint_visual_at(
                &ShapeStyle::rounded(stem_w * 0.5).fill(accent),
                Bounds::xy(stem_w, stem_h),
                [cx - stem_w * 0.5, origin[1] + size * 0.43],
                ctx,
                draw,
            );
        }
        AlertVariant::Success => {
            if let Some(paint) = build_checkmark_paint(size, origin, accent, ctx) {
                draw.color.push(paint);
            }
        }
        AlertVariant::Warning => {
            let stem_w = (size * 0.125).clamp(1.5, 2.5);
            let stem_h = size * 0.34;
            let dot = size * 0.14;
            paint_visual_at(
                &ShapeStyle::rounded(stem_w * 0.5).fill(accent),
                Bounds::xy(stem_w, stem_h),
                [cx - stem_w * 0.5, origin[1] + size * 0.22],
                ctx,
                draw,
            );
            paint_visual_at(
                &ShapeStyle::circle().fill(accent),
                Bounds::xy(dot, dot),
                [cx - dot * 0.5, origin[1] + size * 0.65],
                ctx,
                draw,
            );
        }
        AlertVariant::Danger => {
            if let Some(paint) = build_cross_paint([cx, cy], size * 0.24, 0.85, accent, ctx) {
                draw.color.push(paint);
            }
        }
    }
}

/// Tessellates a crisp, non-overlapping 2-segment mitered checkmark polyline inside a
/// `size x size` square offset by `origin`.
fn build_checkmark_paint(
    size: f32,
    origin: [f32; 2],
    color: Color,
    ctx: &mut Context<'_>,
) -> Option<Paint> {
    if !size.is_finite() || size <= 0.0 {
        return None;
    }

    let p0 = [origin[0] + size * 0.24, origin[1] + size * 0.52];
    let p1 = [origin[0] + size * 0.43, origin[1] + size * 0.70];
    let p2 = [origin[0] + size * 0.76, origin[1] + size * 0.32];
    let half_w = (size * 0.07).clamp(0.75, 2.0);

    let d1 = [p1[0] - p0[0], p1[1] - p0[1]];
    let len1 = d1[0].hypot(d1[1]);
    let d2 = [p2[0] - p1[0], p2[1] - p1[1]];
    let len2 = d2[0].hypot(d2[1]);
    if len1 <= 1e-4 || len2 <= 1e-4 {
        return None;
    }

    let t1 = [d1[0] / len1, d1[1] / len1];
    let t2 = [d2[0] / len2, d2[1] / len2];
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
    let indices = vec![0, 2, 3, 0, 3, 1, 2, 4, 5, 2, 5, 3];
    let mesh = mesh_from_triangles(
        vertices,
        indices,
        Some([
            [origin[0], origin[1], 0.0],
            [origin[0] + size, origin[1] + size, 0.0],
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

/// Tessellates a crisp, strictly non-overlapping 12-vertex `×` cross centered at `center`.
fn build_cross_paint(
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

    let local_pts = [
        [-h, -h],
        [h, -h],
        [h, h],
        [-h, h],
        [-h, -r],
        [h, -r],
        [r, -h],
        [r, h],
        [h, r],
        [-h, r],
        [-r, h],
        [-r, -h],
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
        0, 1, 2, 0, 2, 3,
        4, 5, 1, 4, 1, 0,
        1, 6, 7, 1, 7, 2,
        3, 2, 8, 3, 8, 9,
        11, 0, 3, 11, 3, 10,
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
    use std::marker::PhantomData;
    use std::sync::Mutex;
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

    struct MeasureProbe<V: View> {
        constraints: Constraints,
        observed: Arc<Mutex<Option<Measured>>>,
        child: V,
    }

    impl<V: View> View for MeasureProbe<V> {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            MeasureProbeWidget::<V> {
                constraints: self.constraints,
                observed: Arc::clone(&self.observed),
                _marker: PhantomData,
            }
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            children.child(&self.child);
        }
    }

    struct MeasureProbeWidget<V: View> {
        constraints: Constraints,
        observed: Arc<Mutex<Option<Measured>>>,
        _marker: PhantomData<fn() -> V>,
    }

    impl<V: View> Widget for MeasureProbeWidget<V> {
        type V = MeasureProbe<V>;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            self.constraints = view.constraints;
            Dirty::LAYOUT
        }

        fn measure(
            &self,
            _: Constraints,
            mut children: MeasureChildren<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> Measured {
            let mut out = Measured::default();
            children.for_each(|_, mut child| {
                out = child.measure(self.constraints, ctx);
            });
            out
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            mut children: Children<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            children.for_each(|_, mut child| {
                let m = child.measure(self.constraints, ctx);
                *self.observed.lock().expect("probe lock") = Some(m);
                child.layout(
                    Position {
                        bounds,
                        affine: Matrix4::identity(),
                    },
                    ctx,
                );
            });
            LayoutEffect::Unchanged
        }

        fn render(&self, _: Bounds, _: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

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

    fn click_at(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        pos: [f32; 2],
        env: FrameEnv,
        services: &mut Services,
    ) {
        let moved = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position: pos }),
            }))
            .expect("move event");
        let _ = input::input(tree, &moved, env, services);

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
    fn alert_variants_and_palette_commute_and_preserve_metadata() {
        let light = ControlPalette::light();
        let a = Alert::titled("Saved", "All changes synced to disk.")
            .palette(&light)
            .variant(AlertVariant::Success);
        let b = Alert::titled("Saved", "All changes synced to disk.")
            .variant(AlertVariant::Success)
            .palette(&light);
        let dark_ref = ControlPalette::dark();
        assert_eq!(
            a.appearance.resolve_with(&dark_ref),
            b.appearance.resolve_with(&dark_ref)
        );
        assert_eq!(a.appearance.resolve_with(&dark_ref).accent_color, light.success);

        let dark = ControlPalette::dark();
        assert_eq!(
            AlertStyle::from_palette(&dark, AlertVariant::Info).accent_color,
            dark.info
        );
        assert_eq!(
            AlertStyle::from_palette(&dark, AlertVariant::Success).accent_color,
            dark.success
        );
        assert_eq!(
            AlertStyle::from_palette(&dark, AlertVariant::Warning).accent_color,
            dark.warning
        );
        assert_eq!(
            AlertStyle::from_palette(&dark, AlertVariant::Danger).accent_color,
            dark.danger
        );

        let labeled = Alert::new("Heads up").key(77).label("info-alert");
        assert_eq!(View::key(&labeled), Some(77));
        assert_eq!(View::label(&labeled), Some("info-alert"));
    }

    #[test]
    fn alert_measures_intrinsic_height_without_inflating_under_column_and_renders_all_variants() {
        use crate::layout::{Empty, LayoutExt, column};
        use crate::metrics::CrossAlign;

        let observed = Arc::new(Mutex::new(None));
        let alert = Alert::titled("Deployment Notice", "Rolling update completes in 2 minutes.")
            .variant(AlertVariant::Warning);
        let probe = MeasureProbe {
            constraints: Constraints::from_max_bounds(Bounds::xy(360.0, 1000.0)),
            observed: Arc::clone(&observed),
            child: alert,
        };
        let page = column()
            .cross_align(CrossAlign::Stretch)
            .child(probe)
            .child(Empty::new().sized_px(360.0, 800.0));

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&page, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(360.0, 1000.0), env, &mut services);

        let m = observed.lock().expect("probe lock").expect("measured");
        assert!(m.preferred.y > 0.0 && m.preferred.y < 150.0, "height must stay intrinsic, got {}", m.preferred.y);
        assert_eq!(m.max.x, Constraints::UNBOUNDED);

        // Render all 4 semantic variants cleanly.
        for variant in [
            AlertVariant::Info,
            AlertVariant::Success,
            AlertVariant::Warning,
            AlertVariant::Danger,
        ] {
            let v = Alert::titled("Status", "Details").variant(variant);
            let (mut vtree, mut vservices, venv) = setup_tree(&v, Bounds::xy(320.0, 68.0));
            let scene = render::render(&mut vtree, venv, &mut vservices).expect("render variant");
            // Background + clipped accent stripe + border + icon backdrop + icon glyph(s) + text
            assert!(scene.phases[0].objects.len() >= 5);
            assert!(scene.phases[0].objects[1].mask.is_some());
        }
    }

    #[test]
    fn dismissible_alert_handles_pointer_click_hover_and_keyboard() {
        let dismissed = Arc::new(AtomicUsize::new(0));
        let dismissed_c = Arc::clone(&dismissed);
        let alert = Alert::titled("Connection lost", "Retrying in 5 seconds.")
            .variant(AlertVariant::Danger)
            .on_dismiss(move || {
                dismissed_c.fetch_add(1, Ordering::Relaxed);
            });

        let bounds = Bounds::xy(320.0, 68.0);
        let (mut tree, mut services, env) = setup_tree(&alert, bounds);
        let mut device = DeviceEventState::default();

        // Dismiss button is at top-right: x = 320 - 14 - 22 = 284..306, y = 12..34 -> center (295, 23).
        click_at(&mut device, &mut tree, [40.0, 23.0], env, &mut services);
        assert_eq!(dismissed.load(Ordering::Relaxed), 0);

        click_at(&mut device, &mut tree, [295.0, 23.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Pointer);
        assert_eq!(dismissed.load(Ordering::Relaxed), 1);

        // Keyboard focus via Tab -> Enter and Space dismiss, while Alt+Enter passes through.
        let tab = key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &tab, env, &mut services);

        let alt_enter = key_event(Key::Named(NamedKey::Enter), ElementState::Pressed(1), Modifiers::ALT);
        let _ = input::input(&mut tree, &alt_enter, env, &mut services);
        assert_eq!(dismissed.load(Ordering::Relaxed), 1);

        let enter = key_event(Key::Named(NamedKey::Enter), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &enter, env, &mut services);
        assert_eq!(dismissed.load(Ordering::Relaxed), 2);

        let space_down = key_event(Key::Character(" ".into()), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &space_down, env, &mut services);
        assert_eq!(dismissed.load(Ordering::Relaxed), 2);
        let space_up = key_event(Key::Character(" ".into()), ElementState::Released(1), Modifiers::empty());
        let _ = input::input(&mut tree, &space_up, env, &mut services);
        assert_eq!(dismissed.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn alert_inherits_palette_for_banner_and_texts_switches_live_shadows_and_respects_overrides() {
        use matcha_better_tree::provide::Provide;

        let env = FrameEnv::default();
        let mut services = Services::new();
        let bounds = Bounds::xy(320.0, 72.0);

        let mut accentless = ControlPalette::light();
        accentless.warning = Color::TRANSPARENT;

        // Inherited Alert updates banner, accent stripe, title, and message live Dark -> Light.
        let alert = Alert::titled("Heads up", "Theme switched cleanly.")
            .variant(AlertVariant::Warning);
        let mut tree = Tree::new();
        tree.update(&Provide::new(ControlPalette::dark(), alert.clone()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let dark_scene = render::render(&mut tree, env, &mut services).expect("dark");
        let dark_count = dark_scene.phases[0].objects.len();

        tree.update(&Provide::new(ControlPalette::light(), alert.clone()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let light_scene = render::render(&mut tree, env, &mut services).expect("light");

        // Banner background (0), accent stripe (1), and child text objects all update live.
        assert_ne!(
            dark_scene.phases[0].objects[0].texture,
            light_scene.phases[0].objects[0].texture
        );
        assert_ne!(
            dark_scene.phases[0].objects[1].texture,
            light_scene.phases[0].objects[1].texture
        );
        assert_ne!(
            dark_scene.phases[0].objects.last().expect("msg").texture,
            light_scene.phases[0].objects.last().expect("msg").texture
        );

        // Transparent warning tone omits stripe & status icon (proving actual color read).
        tree.update(&Provide::new(accentless, alert), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let accentless_scene = render::render(&mut tree, env, &mut services).expect("accentless");
        assert!(accentless_scene.phases[0].objects.len() < dark_count);

        // Subtree shadowing: inner Provide shadows outer Provide and prunes outer changes.
        let shadow_alert = Alert::titled("Heads up", "Theme switched cleanly.")
            .variant(AlertVariant::Warning);
        let mut shadow_tree = Tree::new();
        shadow_tree.update(
            &Provide::new(
                ControlPalette::dark(),
                Provide::new(accentless, shadow_alert.clone()),
            ),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut shadow_tree, env, &mut services);
        layout::layout(&mut shadow_tree, bounds, env, &mut services);
        let shadow_1 = render::render(&mut shadow_tree, env, &mut services).expect("shadow 1");
        assert!(shadow_1.phases[0].objects.len() < dark_count);

        shadow_tree.update(
            &Provide::new(
                ControlPalette::light(),
                Provide::new(accentless, shadow_alert),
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

        // Explicit .palette(&dark) ignores ancestor Provide switches (including title & message).
        let explicit = Alert::titled("Heads up", "Theme switched cleanly.")
            .variant(AlertVariant::Warning)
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
        exp_tree.update(&Provide::new(accentless, explicit), env, &mut services);
        let _ = poll::poll(&mut exp_tree, env, &mut services);
        let exp_light = render::render(&mut exp_tree, env, &mut services).expect("exp light");
        assert_eq!(exp_light.phases[0].objects.len(), dark_count);
        assert_eq!(
            exp_dark.phases[0].objects[0].texture,
            exp_light.phases[0].objects[0].texture
        );
        assert_eq!(
            exp_dark.phases[0].objects.last().expect("msg").texture,
            exp_light.phases[0].objects.last().expect("msg").texture
        );
    }
}
