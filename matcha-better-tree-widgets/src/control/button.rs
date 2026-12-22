//! Action button control ([`Button`], [`ButtonVariant`], and [`ButtonStyle`]).
//!
//! `Button` supports labeled text buttons ([`Button::new`]) as well as arbitrary child
//! content ([`Button::with_child`]) with semantic variants (`Primary`, `Secondary`, `Ghost`,
//! `Danger`, `Link`), pointer hover/press states, keyboard `Enter`/`Space` activation, and a crisp
//! `focus_visible` ring. Its retained `Widget` stays private behind [`View::build`].

use std::any::Any;
use std::fmt;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, OnceLock};

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, HitPolicy, InputEffect,
    LayoutEffect, MeasureChildren, MouseRay, PollEffect, PollInfo, View, Widget, WidgetEvent,
};
use nalgebra::{Matrix4, Vector3};

use crate::function::SharedCallback;
use crate::metrics::{EdgeInsets, sanitize_bounds, sanitize_non_negative};
use crate::model::text::TextContent;
use crate::model::{
    Color, CornerRadius, FontWeight, PaintSink, ShapeStyle, Text, TextAlign, TextEngine,
    TextVisual, TextWrap, Visual,
};

use super::style::{
    ControlPalette, FOCUS_RING_WIDTH, PressableState, control_text_style, paint_visual_at,
    resolve_axis_fit,
};

/// Semantic emphasis variant for [`Button`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ButtonVariant {
    /// High-emphasis filled accent button for primary actions.
    Primary,
    /// Neutral bordered button for standard actions (default).
    #[default]
    Secondary,
    /// Borderless transparent-at-rest button for low-emphasis or toolbar actions.
    Ghost,
    /// Destructive red-filled button for irreversible or dangerous actions.
    Danger,
    /// Inline hyperlink-style button with transparent background, accent text, and underline.
    Link,
}

/// Complete visual and spacing styling for [`Button`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ButtonStyle {
    /// Resting fill color.
    pub background: Color,
    /// Fill color while hovered.
    pub hover_background: Color,
    /// Fill color while pressed.
    pub pressed_background: Color,
    /// Fill color while disabled.
    pub disabled_background: Color,
    /// Resting/hovered inner border width in logical pixels.
    pub border_width: f32,
    /// Resting and disabled inner border color.
    pub border_color: Color,
    /// Hovered and pressed inner border color.
    pub hover_border_color: Color,
    /// Keyboard focus-visible outline color.
    pub focus_ring_color: Color,
    /// Foreground text color applied to labels built via [`Button::new`].
    pub foreground: Color,
    /// Foreground text color applied when disabled.
    pub disabled_foreground: Color,
    /// Corner radii (default `6.0` uniform).
    pub radius: CornerRadius,
    /// Inner content padding (default `14.0` horizontal, `7.0` vertical).
    pub padding: EdgeInsets,
}

impl ButtonStyle {
    /// Derives a [`ButtonStyle`] for `variant` from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette, variant: ButtonVariant) -> Self {
        let radius = CornerRadius::all(6.0);
        let padding = EdgeInsets::symmetric(14.0, 7.0);
        match variant {
            ButtonVariant::Primary => Self {
                background: palette.accent,
                hover_background: palette.accent_hover,
                pressed_background: palette.accent_pressed,
                disabled_background: palette.disabled_bg,
                border_width: 0.0,
                border_color: Color::TRANSPARENT,
                hover_border_color: Color::TRANSPARENT,
                focus_ring_color: palette.focus_ring,
                foreground: palette.text_on_accent,
                disabled_foreground: palette.disabled_fg,
                radius,
                padding,
            },
            ButtonVariant::Secondary => Self {
                background: palette.surface,
                hover_background: palette.surface_hover,
                pressed_background: palette.surface_pressed,
                disabled_background: palette.disabled_bg,
                border_width: 1.0,
                border_color: palette.border,
                hover_border_color: palette.border_strong,
                focus_ring_color: palette.focus_ring,
                foreground: palette.text,
                disabled_foreground: palette.disabled_fg,
                radius,
                padding,
            },
            ButtonVariant::Ghost => Self {
                background: Color::TRANSPARENT,
                hover_background: palette.surface_hover,
                pressed_background: palette.surface_pressed,
                disabled_background: Color::TRANSPARENT,
                border_width: 0.0,
                border_color: Color::TRANSPARENT,
                hover_border_color: Color::TRANSPARENT,
                focus_ring_color: palette.focus_ring,
                foreground: palette.text,
                disabled_foreground: palette.disabled_fg,
                radius,
                padding,
            },
            ButtonVariant::Danger => Self {
                background: palette.danger,
                hover_background: palette.danger_hover,
                pressed_background: palette.danger_pressed,
                disabled_background: palette.disabled_bg,
                border_width: 0.0,
                border_color: Color::TRANSPARENT,
                hover_border_color: Color::TRANSPARENT,
                focus_ring_color: palette.focus_ring,
                foreground: palette.text_on_accent,
                disabled_foreground: palette.disabled_fg,
                radius,
                padding,
            },
            ButtonVariant::Link => Self {
                background: Color::TRANSPARENT,
                hover_background: Color::TRANSPARENT,
                pressed_background: Color::TRANSPARENT,
                disabled_background: Color::TRANSPARENT,
                border_width: 0.0,
                border_color: Color::TRANSPARENT,
                hover_border_color: Color::TRANSPARENT,
                focus_ring_color: palette.focus_ring,
                foreground: palette.accent,
                disabled_foreground: palette.disabled_fg,
                radius: CornerRadius::all(4.0),
                padding: EdgeInsets::symmetric(2.0, 2.0),
            },
        }
    }
}

impl Default for ButtonStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::dark(), ButtonVariant::Secondary)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ButtonAppearance {
    Inherited(ButtonVariant),
    Palette {
        palette: ControlPalette,
        variant: ButtonVariant,
    },
    Custom(ButtonStyle),
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct LinkUnderline {
    resting: Color,
    hover: Color,
    pressed: Color,
    disabled: Color,
}

impl ButtonAppearance {
    #[must_use]
    fn resolve(self) -> ButtonStyle {
        match self {
            Self::Inherited(variant) => {
                ButtonStyle::from_palette(&ControlPalette::default(), variant)
            }
            Self::Palette { palette, variant } => ButtonStyle::from_palette(&palette, variant),
            Self::Custom(style) => style,
        }
    }

    #[must_use]
    fn resolve_with_ctx(self, ctx: &mut Context<'_>) -> (ButtonStyle, Option<LinkUnderline>) {
        match self {
            Self::Inherited(variant) => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                (
                    ButtonStyle::from_palette(&palette, variant),
                    link_underline_for(palette, variant),
                )
            }
            Self::Palette { palette, variant } => (
                ButtonStyle::from_palette(&palette, variant),
                link_underline_for(palette, variant),
            ),
            Self::Custom(style) => (style, None),
        }
    }
}

#[must_use]
fn link_underline_for(palette: ControlPalette, variant: ButtonVariant) -> Option<LinkUnderline> {
    if variant == ButtonVariant::Link {
        Some(LinkUnderline {
            resting: palette.accent.with_alpha(0.55),
            hover: palette.accent_hover,
            pressed: palette.accent_pressed,
            disabled: palette.disabled_fg.with_alpha(0.4),
        })
    } else {
        None
    }
}

/// Interactive button supporting labeled text ([`Button::new`]) or custom content
/// ([`Button::with_child`]).
///
/// Clicking or pressing `Enter`/`Space` while focused invokes [`Self::on_click`], which
/// takes a zero-argument callback compatible with [`crate::function::EventSenderExt::emit`].
pub struct Button<V: View> {
    child: V,
    label_text: Option<String>,
    appearance: ButtonAppearance,
    disabled: bool,
    on_click: Option<SharedCallback<()>>,
    key: Option<u64>,
    label: Option<String>,
    themed_label: OnceLock<ThemedButtonLabel>,
}

impl<V: View + Clone> Clone for Button<V> {
    fn clone(&self) -> Self {
        Self {
            child: self.child.clone(),
            label_text: self.label_text.clone(),
            appearance: self.appearance,
            disabled: self.disabled,
            on_click: self.on_click.clone(),
            key: self.key,
            label: self.label.clone(),
            themed_label: OnceLock::new(),
        }
    }
}

impl Button<Text> {
    /// Creates a labeled text button styled with [`ButtonVariant::Secondary`] and the
    /// nearest inherited [`ControlPalette`] (defaulting to [`ControlPalette::dark`]).
    ///
    /// Subsequent `.variant(...)`, `.palette(...)`, `.style(...)`, and `.disabled(...)`
    /// calls automatically update the label's foreground color.
    #[must_use]
    pub fn new(label: impl Into<String>) -> Self {
        let text: String = label.into();
        let appearance = ButtonAppearance::Inherited(ButtonVariant::Secondary);
        let fg = appearance.resolve().foreground;
        let child = Text::new(text.clone())
            .style(control_text_style(fg).font_weight(FontWeight::MEDIUM))
            .wrap(TextWrap::NoWrap);
        Self {
            child,
            label_text: Some(text),
            appearance,
            disabled: false,
            on_click: None,
            key: None,
            label: None,
            themed_label: OnceLock::new(),
        }
    }
}

impl<V: View> Button<V> {
    /// Creates a button wrapping an arbitrary child [`View`] (such as an icon or row).
    ///
    /// Unlike [`Button::new`], custom children keep their own colors unmodified.
    #[must_use]
    pub fn with_child(child: V) -> Self {
        Self {
            child,
            label_text: None,
            appearance: ButtonAppearance::Inherited(ButtonVariant::Secondary),
            disabled: false,
            on_click: None,
            key: None,
            label: None,
            themed_label: OnceLock::new(),
        }
    }

    /// Selects a semantic [`ButtonVariant`], preserving any previously chosen palette.
    #[must_use]
    pub fn variant(mut self, variant: ButtonVariant) -> Self {
        let _ = self.themed_label.take();
        self.appearance = match self.appearance {
            ButtonAppearance::Inherited(_) | ButtonAppearance::Custom(_) => {
                ButtonAppearance::Inherited(variant)
            }
            ButtonAppearance::Palette { palette, .. } => {
                ButtonAppearance::Palette { palette, variant }
            }
        };
        self.sync_label_foreground();
        self
    }

    /// Applies `palette`, preserving any previously chosen [`ButtonVariant`].
    #[must_use]
    pub fn palette(mut self, palette: &ControlPalette) -> Self {
        let _ = self.themed_label.take();
        let variant = match self.appearance {
            ButtonAppearance::Inherited(variant) | ButtonAppearance::Palette { variant, .. } => {
                variant
            }
            ButtonAppearance::Custom(_) => ButtonVariant::Secondary,
        };
        self.appearance = ButtonAppearance::Palette {
            palette: *palette,
            variant,
        };
        self.sync_label_foreground();
        self
    }

    /// Overrides the full [`ButtonStyle`] explicitly.
    #[must_use]
    pub fn style(mut self, style: ButtonStyle) -> Self {
        let _ = self.themed_label.take();
        self.appearance = ButtonAppearance::Custom(style);
        self.sync_label_foreground();
        self
    }

    /// Disables pointer clicks, keyboard activation, focusability, and hover states.
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        let _ = self.themed_label.take();
        self.disabled = disabled;
        self.sync_label_foreground();
        self
    }

    /// Registers a zero-argument callback invoked on pointer click or `Enter`/`Space` activation.
    #[must_use]
    pub fn on_click(mut self, handler: impl Fn() + utils::MaybeSendSync + 'static) -> Self {
        self.on_click = Some(Arc::new(move |()| handler()));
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

    fn sync_label_foreground(&mut self) {
        if self.label_text.is_none() {
            return;
        }
        let style = self.appearance.resolve();
        let fg = if self.disabled {
            style.disabled_foreground
        } else {
            style.foreground
        };
        if let Some(text) = (&mut self.child as &mut dyn Any).downcast_mut::<Text>() {
            let prev = std::mem::replace(text, Text::new(""));
            *text = prev.color(fg);
        }
    }
}

impl<V: View + fmt::Debug> fmt::Debug for Button<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Button")
            .field("child", &self.child)
            .field("appearance", &self.appearance)
            .field("disabled", &self.disabled)
            .field("has_on_click", &self.on_click.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl<V: View> View for Button<V> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        ButtonWidget::<V> {
            appearance: self.appearance,
            pressable: PressableState::new(self.disabled),
            on_click: self.on_click.clone(),
            _marker: PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        if let Some(text) = &self.label_text {
            let themed = self.themed_label.get_or_init(|| ThemedButtonLabel {
                text: text.clone(),
                appearance: self.appearance,
                disabled: self.disabled,
            });
            children.child(themed);
        } else {
            children.child(&self.child);
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct ThemedButtonLabel {
    text: String,
    appearance: ButtonAppearance,
    disabled: bool,
}

impl View for ThemedButtonLabel {
    type ChildData = ();

    fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        let initial_version = ctx
            .context()
            .resource::<TextEngine>()
            .map(|engine| engine.version());
        ThemedButtonLabelWidget {
            text: self.text.clone(),
            appearance: self.appearance,
            disabled: self.disabled,
            font_version: Mutex::new(initial_version),
        }
    }
}

struct ThemedButtonLabelWidget {
    text: String,
    appearance: ButtonAppearance,
    disabled: bool,
    font_version: Mutex<Option<(u64, u64)>>,
}

impl ThemedButtonLabelWidget {
    fn check_font_generation(&self, ctx: &Context<'_>) -> bool {
        let Some(engine) = ctx.resource::<TextEngine>() else {
            return false;
        };
        let current = engine.version();
        let mut version = self
            .font_version
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *version != Some(current) {
            let had_prev = version.is_some();
            *version = Some(current);
            had_prev
        } else {
            false
        }
    }
}

impl Widget for ThemedButtonLabelWidget {
    type V = ThemedButtonLabel;

    fn update(&mut self, view: &Self::V, ctx: &mut Context<'_>) -> Dirty {
        let font_changed = self.check_font_generation(ctx);
        let text_changed = self.text != view.text;
        let visual_changed =
            self.appearance != view.appearance || self.disabled != view.disabled;
        self.text.clone_from(&view.text);
        self.appearance = view.appearance;
        self.disabled = view.disabled;

        if font_changed || text_changed {
            Dirty::LAYOUT | Dirty::RENDER
        } else if visual_changed {
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }

    fn poll(&mut self, info: PollInfo, ctx: &mut Context<'_>) -> PollEffect {
        let font_changed = self.check_font_generation(ctx);
        match info.phase.default_effect() {
            PollEffect::Keep { dirty, next_poll } => PollEffect::Keep {
                dirty: if font_changed {
                    dirty | Dirty::LAYOUT | Dirty::RENDER
                } else {
                    dirty
                },
                next_poll,
            },
            PollEffect::Enter { dirty, next_poll } => PollEffect::Enter {
                dirty: if font_changed {
                    dirty | Dirty::LAYOUT | Dirty::RENDER
                } else {
                    dirty
                },
                next_poll,
            },
            PollEffect::FinishExit => PollEffect::FinishExit,
        }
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
        if self.text.is_empty() {
            return Measured::exact(Bounds::xy(0.0, 0.0));
        }
        let engine = ctx.get_or_init_resource(TextEngine::new);
        {
            let mut version = self
                .font_version
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if version.is_none() {
                *version = Some(engine.version());
            }
        }
        let style = control_text_style(Color::WHITE).font_weight(FontWeight::MEDIUM);
        let content = TextContent::Plain(self.text.clone());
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
        let (style, _) = self.appearance.resolve_with_ctx(ctx);
        let fg = if self.disabled {
            style.disabled_foreground
        } else {
            style.foreground
        };
        let visual = TextVisual::new(self.text.clone())
            .style(control_text_style(fg).font_weight(FontWeight::MEDIUM))
            .wrap(TextWrap::NoWrap);
        let mut draw = Draw::default();
        visual.paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        draw
    }
}

struct ButtonWidget<V: View> {
    appearance: ButtonAppearance,
    pressable: PressableState,
    on_click: Option<SharedCallback<()>>,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View> ButtonWidget<V> {
    fn resolved_shape(&self, style: ButtonStyle) -> ShapeStyle {
        let state = self.pressable.click_state();
        let fill = if state.disabled {
            style.disabled_background
        } else if state.pressed {
            style.pressed_background
        } else if state.hovered {
            style.hover_background
        } else {
            style.background
        };

        let mut shape = ShapeStyle::rounded_corners(style.radius).fill(fill);
        if state.focus_visible {
            shape = shape.stroke(FOCUS_RING_WIDTH, style.focus_ring_color);
        } else {
            let bw = sanitize_non_negative(style.border_width);
            if bw > 0.0 {
                let border_color = if state.disabled {
                    style.border_color
                } else if state.hovered || state.pressed {
                    style.hover_border_color
                } else {
                    style.border_color
                };
                if !border_color.is_transparent() {
                    shape = shape.stroke(bw, border_color);
                }
            }
        }
        shape
    }
}

impl<V: View> Widget for ButtonWidget<V> {
    type V = Button<V>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let layout_changed =
            self.appearance.resolve().padding != view.appearance.resolve().padding;
        let render_changed = self.appearance != view.appearance;
        self.appearance = view.appearance;
        self.on_click = view.on_click.clone();

        let mut dirty = self.pressable.set_disabled(view.disabled);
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
        ctx: &mut Context<'_>,
    ) -> InputEffect {
        let shape = ShapeStyle::rounded_corners(self.appearance.resolve().radius);
        let on_click = &self.on_click;
        self.pressable.handle_input(
            event,
            |ray| shape.hit_test(bounds, ray, ctx),
            || {
                if let Some(cb) = on_click {
                    cb(());
                }
            },
        )
    }

    fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
        self.pressable.handle_notify(event)
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::OPAQUE
    }

    fn focus_policy(&self) -> FocusPolicy {
        self.pressable.focus_policy()
    }

    fn cursor(&self, _bounds: Bounds, _ray: MouseRay, _ctx: &mut Context<'_>) -> Option<CursorIcon> {
        self.pressable.cursor()
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> bool {
        ShapeStyle::rounded_corners(self.appearance.resolve().radius).hit_test(bounds, ray, ctx)
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let padding = self.appearance.resolve().padding;
        let inner = padding.deflate_constraints(constraints);
        let mut child_m = None;
        children.for_each(|_, mut child| {
            let m = child.measure(inner, ctx);
            if child_m.is_none() {
                child_m = Some(m);
            }
        });
        padding.inflate_measured(child_m.unwrap_or_default())
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let padding = self.appearance.resolve().padding;
        let inner = padding.deflate_bounds(bounds);
        let child_constraints = Constraints::new(
            [0.0, inner.x],
            [0.0, inner.y],
            [0.0, inner.z],
        );
        children.for_each(|_, mut child| {
            let cm = child.measure(child_constraints, ctx);
            let cw = resolve_axis_fit(inner.x, cm.min.x, cm.max.x);
            let ch = resolve_axis_fit(inner.y, cm.min.y, cm.max.y);
            let ox = padding.left() + (inner.x - cw) * 0.5;
            let oy = padding.top() + (inner.y - ch) * 0.5;
            child.layout(
                Position {
                    bounds: Bounds::new(cw, ch, cm.preferred.z),
                    affine: Matrix4::new_translation(&Vector3::new(ox, oy, 0.0)),
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        let (style, link_underline) = self.appearance.resolve_with_ctx(ctx);
        self.resolved_shape(style)
            .paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        if let Some(underline) = link_underline {
            let pad_l = style.padding.left();
            let pad_r = style.padding.right();
            let bar_w = (bounds.x - pad_l - pad_r).max(0.0);
            let bar_h = 1.0_f32;
            if bar_w > 0.0 && bounds.y >= bar_h {
                let state = self.pressable.click_state();
                let color = if state.disabled {
                    underline.disabled
                } else if state.pressed {
                    underline.pressed
                } else if state.hovered {
                    underline.hover
                } else {
                    underline.resting
                };
                let bar_y = (bounds.y - style.padding.bottom())
                    .clamp(0.0, (bounds.y - bar_h).max(0.0));
                paint_visual_at(
                    &ShapeStyle::rect().fill(color),
                    Bounds::xy(bar_w, bar_h),
                    [pad_l, bar_y],
                    ctx,
                    &mut draw,
                );
            }
        }
        draw
    }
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

    fn click_at(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        pos: [f32; 2],
        env: FrameEnv,
        services: &mut Services,
    ) {
        for ev_data in [
            DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position: pos }),
            },
            DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Pressed(0),
                    button: PhysicalMouseButton::Left,
                }),
            },
            DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Released(0),
                    button: PhysicalMouseButton::Left,
                }),
            },
        ] {
            let ev = device
                .process(DeviceEvent::stateless(ev_data))
                .expect("mouse event");
            let _ = input::input(tree, &ev, env, services);
        }
    }

    fn key_event(logical_key: Key, state: ElementState) -> DeviceEvent {
        let mut snapshot = KeyboardState::new();
        snapshot.modifiers_changed(Modifiers::empty());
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
    fn button_pointer_click_keyboard_activation_and_focus_ring() {
        let count = Arc::new(AtomicUsize::new(0));
        let count_c = Arc::clone(&count);
        let btn = Button::new("Save")
            .variant(ButtonVariant::Primary)
            .key(3)
            .label("save-btn")
            .on_click(move || {
                count_c.fetch_add(1, Ordering::Relaxed);
            });
        assert_eq!(View::key(&btn), Some(3));
        assert_eq!(View::label(&btn), Some("save-btn"));

        let (mut tree, mut services, env) = setup_tree(&btn, Bounds::xy(120.0, 36.0));

        // Unfocused Primary button renders fill (no border) + text child.
        let scene_before = render::render(&mut tree, env, &mut services).expect("render");
        let objects_before = scene_before.phases[0].objects.len();

        // Tab focuses the button (focus_visible = true) -> adds focus ring stroke paint.
        let tab = key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(1));
        let _ = input::input(&mut tree, &tab, env, &mut services);
        let scene_focused = render::render(&mut tree, env, &mut services).expect("render focused");
        assert_eq!(scene_focused.phases[0].objects.len(), objects_before + 1);

        // Enter activates immediately.
        let enter = key_event(Key::Named(NamedKey::Enter), ElementState::Pressed(1));
        let _ = input::input(&mut tree, &enter, env, &mut services);
        assert_eq!(count.load(Ordering::Relaxed), 1);

        // Space press then release activates once.
        let space_down = key_event(Key::Character(" ".into()), ElementState::Pressed(1));
        let _ = input::input(&mut tree, &space_down, env, &mut services);
        assert_eq!(count.load(Ordering::Relaxed), 1);
        let space_up = key_event(Key::Character(" ".into()), ElementState::Released(1));
        let _ = input::input(&mut tree, &space_up, env, &mut services);
        assert_eq!(count.load(Ordering::Relaxed), 2);

        // Pointer click inside button fires once more.
        let mut device = DeviceEventState::default();
        click_at(&mut device, &mut tree, [60.0, 18.0], env, &mut services);
        assert_eq!(count.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn disabled_button_ignores_clicks_and_keyboard_and_variant_palette_order_is_commutative() {
        let count = Arc::new(AtomicUsize::new(0));
        let count_c = Arc::clone(&count);
        let btn = Button::new("Delete")
            .variant(ButtonVariant::Danger)
            .disabled(true)
            .on_click(move || {
                count_c.fetch_add(1, Ordering::Relaxed);
            });

        let (mut tree, mut services, env) = setup_tree(&btn, Bounds::xy(100.0, 32.0));
        let mut device = DeviceEventState::default();
        click_at(&mut device, &mut tree, [50.0, 16.0], env, &mut services);
        let tab = key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(1));
        let _ = input::input(&mut tree, &tab, env, &mut services);
        let enter = key_event(Key::Named(NamedKey::Enter), ElementState::Pressed(1));
        let _ = input::input(&mut tree, &enter, env, &mut services);
        assert_eq!(count.load(Ordering::Relaxed), 0);

        let light = ControlPalette::light();
        let a = Button::new("Ok").palette(&light).variant(ButtonVariant::Primary);
        let b = Button::new("Ok").variant(ButtonVariant::Primary).palette(&light);
        assert_eq!(a.appearance.resolve(), b.appearance.resolve());
        assert_eq!(
            a.appearance.resolve(),
            ButtonStyle::from_palette(&light, ButtonVariant::Primary)
        );

        let expected_text = |label: &str, color: Color| {
            Text::new(label)
                .style(control_text_style(color).font_weight(FontWeight::MEDIUM))
                .wrap(TextWrap::NoWrap)
        };
        let dark = ControlPalette::dark();
        let danger = Button::new("Remove").variant(ButtonVariant::Danger);
        assert_eq!(danger.child, expected_text("Remove", dark.text_on_accent));

        let light_sec = Button::new("Cancel").palette(&light);
        assert_eq!(light_sec.child, expected_text("Cancel", light.text));

        let disabled_btn = Button::new("Save").palette(&light).disabled(true);
        assert_eq!(disabled_btn.child, expected_text("Save", light.disabled_fg));
    }

    #[test]
    fn with_child_builds_custom_content_button() {
        let count = Arc::new(AtomicUsize::new(0));
        let count_c = Arc::clone(&count);
        let btn = Button::with_child(Text::new("Custom"))
            .variant(ButtonVariant::Ghost)
            .on_click(move || {
                count_c.fetch_add(1, Ordering::Relaxed);
            });

        let (mut tree, mut services, env) = setup_tree(&btn, Bounds::xy(90.0, 32.0));
        let mut device = DeviceEventState::default();
        click_at(&mut device, &mut tree, [45.0, 16.0], env, &mut services);
        assert_eq!(count.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn link_variant_style_underline_hover_and_click() {
        let dark = ControlPalette::dark();
        let light = ControlPalette::light();
        for palette in [dark, light] {
            let style = ButtonStyle::from_palette(&palette, ButtonVariant::Link);
            assert_eq!(style.background, Color::TRANSPARENT);
            assert_eq!(style.hover_background, Color::TRANSPARENT);
            assert_eq!(style.pressed_background, Color::TRANSPARENT);
            assert_eq!(style.disabled_background, Color::TRANSPARENT);
            assert_eq!(style.border_width, 0.0);
            assert_eq!(style.border_color, Color::TRANSPARENT);
            assert_eq!(style.hover_border_color, Color::TRANSPARENT);
            assert_eq!(style.foreground, palette.accent);
            assert_eq!(style.disabled_foreground, palette.disabled_fg);
            assert_eq!(style.padding, EdgeInsets::symmetric(2.0, 2.0));
        }

        let count = Arc::new(AtomicUsize::new(0));
        let count_c = Arc::clone(&count);
        let link = Button::new("Learn more")
            .variant(ButtonVariant::Link)
            .palette(&light)
            .on_click(move || {
                count_c.fetch_add(1, Ordering::Relaxed);
            });
        assert_eq!(
            link.child,
            Text::new("Learn more")
                .style(control_text_style(light.accent).font_weight(FontWeight::MEDIUM))
                .wrap(TextWrap::NoWrap)
        );
        let disabled_link = Button::new("Learn more")
            .variant(ButtonVariant::Link)
            .palette(&light)
            .disabled(true);
        assert_eq!(
            disabled_link.child,
            Text::new("Learn more")
                .style(control_text_style(light.disabled_fg).font_weight(FontWeight::MEDIUM))
                .wrap(TextWrap::NoWrap)
        );

        let (mut tree, mut services, env) = setup_tree(&link, Bounds::xy(100.0, 24.0));
        let resting = render::render(&mut tree, env, &mut services).expect("render link");
        // Transparent background emits no fill object; object 0 is the 1px underline bar.
        assert!(!resting.phases[0].objects.is_empty());
        let resting_underline_tex = resting.phases[0].objects[0].texture;

        // Hovering strengthens underline color without rebuilding the view.
        let mut device = DeviceEventState::default();
        let mv = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved {
                    position: [40.0, 12.0],
                }),
            }))
            .expect("move");
        let _ = input::input(&mut tree, &mv, env, &mut services);
        let hovered = render::render(&mut tree, env, &mut services).expect("render hovered link");
        assert_ne!(
            hovered.phases[0].objects[0].texture, resting_underline_tex,
            "hovering Link button should repaint underline bar"
        );

        // Tab focus (while unfocused) adds focus ring alongside underline.
        let before_focus = hovered.phases[0].objects.len();
        let tab = key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(1));
        let _ = input::input(&mut tree, &tab, env, &mut services);
        let focused = render::render(&mut tree, env, &mut services).expect("render focused link");
        assert_eq!(focused.phases[0].objects.len(), before_focus + 1);

        // Clicking activates callback.
        click_at(&mut device, &mut tree, [40.0, 12.0], env, &mut services);
        assert_eq!(count.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn button_inherits_provided_control_palette_and_respects_explicit_override() {
        use std::path::Path;

        use matcha_better_tree::provide::Provide;

        use crate::model::{GenericFamily, TextEngine};

        let setup_with_font = |view: &Provide<ControlPalette, Button<Text>>| {
            let env = FrameEnv::default();
            let mut services = Services::new();
            let font_path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../matcha-web/src/assets/NotoSansJP-VF.ttf");
            let engine = if let Ok(bytes) = std::fs::read(&font_path) {
                let engine = TextEngine::empty();
                assert!(engine.register_font_bytes(bytes) > 0);
                assert!(engine.set_generic_family(GenericFamily::SansSerif, "Noto Sans JP"));
                engine
            } else {
                TextEngine::new()
            };
            services.insert_resource(engine);
            let mut tree = Tree::new();
            tree.update(view, env, &mut services);
            let _ = poll::poll(&mut tree, env, &mut services);
            layout::layout(&mut tree, Bounds::xy(120.0, 36.0), env, &mut services);
            (tree, services, env)
        };

        let dark = ControlPalette::dark();
        let light = ControlPalette::light();

        // Inherited Secondary button (even after `.variant(...)`) follows Provide Dark <-> Light.
        let make_inherited = || Button::new("Save").variant(ButtonVariant::Secondary);
        let (mut tree, mut services, env) = setup_with_font(&Provide::new(dark, make_inherited()));
        let dark_textures: Vec<_> = render::render(&mut tree, env, &mut services)
            .expect("dark")
            .phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        // Fill + border + text label = 3 objects.
        assert_eq!(dark_textures.len(), 3);

        tree.update(&Provide::new(light, make_inherited()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let light_textures: Vec<_> = render::render(&mut tree, env, &mut services)
            .expect("light")
            .phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        assert_eq!(light_textures.len(), 3);
        assert_ne!(light_textures[0], dark_textures[0], "button fill must update");
        assert_ne!(light_textures[1], dark_textures[1], "button border must update");
        assert_ne!(light_textures[2], dark_textures[2], "button label must update");

        // Explicit `.palette(&dark)` overrides ancestor `Provide(light)`.
        let make_explicit = || Button::new("Save").palette(&dark);
        let (mut ov_tree, mut ov_services, ov_env) =
            setup_with_font(&Provide::new(light, make_explicit()));
        let ov_1: Vec<_> = render::render(&mut ov_tree, ov_env, &mut ov_services)
            .expect("ov1")
            .phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        ov_tree.update(&Provide::new(dark, make_explicit()), ov_env, &mut ov_services);
        let _ = poll::poll(&mut ov_tree, ov_env, &mut ov_services);
        let ov_2: Vec<_> = render::render(&mut ov_tree, ov_env, &mut ov_services)
            .expect("ov2")
            .phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        assert_eq!(
            ov_1, ov_2,
            "explicit .palette() must override ancestor Provide<ControlPalette>"
        );
    }
}
