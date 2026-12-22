//! Controlled ON/OFF toggle button control ([`ToggleButton`] and [`ToggleButtonStyle`]).
//!
//! `ToggleButton` renders a pressable button representing a binary toggled state (`pressed`),
//! supporting labeled text ([`ToggleButton::new`]) or arbitrary child content
//! ([`ToggleButton::with_child`]). Clicking or pressing `Enter`/`Space` while focused emits
//! `!pressed` via [`ToggleButton::on_change`]. Its retained `Widget` stays private behind
//! [`View::build`].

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
    ControlPalette, FOCUS_RING_WIDTH, PressableState, control_text_style, resolve_axis_fit,
};

/// Complete visual and spacing styling descriptor for [`ToggleButton`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToggleButtonStyle {
    /// Resting fill color when toggled off (`pressed == false`).
    pub background_off: Color,
    /// Fill color while hovered and toggled off.
    pub hover_background_off: Color,
    /// Fill color while actively pressed and toggled off.
    pub active_background_off: Color,
    /// Resting fill color when toggled on (`pressed == true`).
    pub background_on: Color,
    /// Fill color while hovered and toggled on.
    pub hover_background_on: Color,
    /// Fill color while actively pressed and toggled on.
    pub active_background_on: Color,
    /// Fill color while disabled.
    pub disabled_background: Color,
    /// Resting and hovered inner border width in logical pixels (default `1.0`).
    pub border_width: f32,
    /// Resting and disabled inner border color when toggled off.
    pub border_color_off: Color,
    /// Hovered and active inner border color when toggled off.
    pub hover_border_color_off: Color,
    /// Resting inner border color when toggled on.
    pub border_color_on: Color,
    /// Hovered and active inner border color when toggled on.
    pub hover_border_color_on: Color,
    /// Keyboard focus-visible outline color.
    pub focus_ring_color: Color,
    /// Foreground text color applied to labels built via [`ToggleButton::new`] when off.
    pub foreground_off: Color,
    /// Foreground text color applied to labels built via [`ToggleButton::new`] when on.
    pub foreground_on: Color,
    /// Foreground text color applied when disabled.
    pub disabled_foreground: Color,
    /// Corner radii (default `6.0` uniform).
    pub radius: CornerRadius,
    /// Inner content padding (default `12.0` horizontal, `6.0` vertical).
    pub padding: EdgeInsets,
}

impl ToggleButtonStyle {
    /// Derives a [`ToggleButtonStyle`] from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            background_off: palette.surface,
            hover_background_off: palette.surface_hover,
            active_background_off: palette.surface_pressed,
            background_on: palette.accent,
            hover_background_on: palette.accent_hover,
            active_background_on: palette.accent_pressed,
            disabled_background: palette.disabled_bg,
            border_width: 1.0,
            border_color_off: palette.border,
            hover_border_color_off: palette.border_strong,
            border_color_on: palette.accent,
            hover_border_color_on: palette.accent_hover,
            focus_ring_color: palette.focus_ring,
            foreground_off: palette.text,
            foreground_on: palette.text_on_accent,
            disabled_foreground: palette.disabled_fg,
            radius: CornerRadius::all(6.0),
            padding: EdgeInsets::symmetric(12.0, 6.0),
        }
    }
}

impl Default for ToggleButtonStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::default())
    }
}

#[derive(Debug, Clone, PartialEq)]
enum ToggleButtonAppearance {
    Inherited,
    Explicit(Box<ToggleButtonStyle>),
}

impl ToggleButtonAppearance {
    #[must_use]
    fn layout_style(&self) -> ToggleButtonStyle {
        match self {
            Self::Inherited => ToggleButtonStyle::default(),
            Self::Explicit(style) => **style,
        }
    }

    #[must_use]
    fn resolve(&self, ctx: &mut Context<'_>) -> ToggleButtonStyle {
        match self {
            Self::Inherited => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                ToggleButtonStyle::from_palette(&palette)
            }
            Self::Explicit(style) => **style,
        }
    }
}

/// Interactive controlled ON/OFF toggle button supporting labeled text ([`ToggleButton::new`])
/// or custom child content ([`ToggleButton::with_child`]).
pub struct ToggleButton<V: View> {
    child: V,
    label_text: Option<String>,
    pressed: bool,
    appearance: ToggleButtonAppearance,
    disabled: bool,
    on_change: Option<SharedCallback<bool>>,
    key: Option<u64>,
    label: Option<String>,
    themed_label: OnceLock<ThemedToggleLabel>,
}

impl<V: View + Clone> Clone for ToggleButton<V> {
    fn clone(&self) -> Self {
        Self {
            child: self.child.clone(),
            label_text: self.label_text.clone(),
            pressed: self.pressed,
            appearance: self.appearance.clone(),
            disabled: self.disabled,
            on_change: self.on_change.clone(),
            key: self.key,
            label: self.label.clone(),
            themed_label: OnceLock::new(),
        }
    }
}

impl ToggleButton<Text> {
    /// Creates a labeled toggle button in the given `pressed` state using the nearest inherited
    /// [`ControlPalette`] (defaulting to [`ControlPalette::dark`]).
    ///
    /// Subsequent `.palette(...)`, `.style(...)`, and `.disabled(...)` calls automatically
    /// synchronize the label's foreground color regardless of call order.
    #[must_use]
    pub fn new(label: impl Into<String>, pressed: bool) -> Self {
        let text: String = label.into();
        let style = ToggleButtonStyle::default();
        let fg = if pressed {
            style.foreground_on
        } else {
            style.foreground_off
        };
        let child = Text::new(text.clone())
            .style(control_text_style(fg).font_weight(FontWeight::MEDIUM))
            .wrap(TextWrap::NoWrap);
        Self {
            child,
            label_text: Some(text),
            pressed,
            appearance: ToggleButtonAppearance::Inherited,
            disabled: false,
            on_change: None,
            key: None,
            label: None,
            themed_label: OnceLock::new(),
        }
    }
}

impl<V: View> ToggleButton<V> {
    /// Creates a toggle button wrapping an arbitrary child [`View`] (such as an icon or row).
    ///
    /// Unlike [`ToggleButton::new`], custom children keep their own colors unmodified.
    #[must_use]
    pub fn with_child(child: V, pressed: bool) -> Self {
        Self {
            child,
            label_text: None,
            pressed,
            appearance: ToggleButtonAppearance::Inherited,
            disabled: false,
            on_change: None,
            key: None,
            label: None,
            themed_label: OnceLock::new(),
        }
    }

    /// Overrides the full [`ToggleButtonStyle`] explicitly.
    #[must_use]
    pub fn style(mut self, style: ToggleButtonStyle) -> Self {
        let _ = self.themed_label.take();
        self.appearance = ToggleButtonAppearance::Explicit(Box::new(style));
        self.sync_label_foreground();
        self
    }

    /// Applies a [`ToggleButtonStyle`] derived from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(ToggleButtonStyle::from_palette(palette))
    }

    /// Disables pointer clicks, keyboard activation, focusability, and hover states.
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        let _ = self.themed_label.take();
        self.disabled = disabled;
        self.sync_label_foreground();
        self
    }

    /// Registers a callback invoked with `!pressed` on click or `Enter`/`Space` activation.
    #[must_use]
    pub fn on_change(mut self, handler: impl Fn(bool) + utils::MaybeSendSync + 'static) -> Self {
        self.on_change = Some(Arc::new(handler));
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
        let style = self.appearance.layout_style();
        let fg = if self.disabled {
            style.disabled_foreground
        } else if self.pressed {
            style.foreground_on
        } else {
            style.foreground_off
        };
        if let Some(text) = (&mut self.child as &mut dyn Any).downcast_mut::<Text>() {
            let prev = std::mem::replace(text, Text::new(""));
            *text = prev.color(fg);
        }
    }
}

impl<V: View + fmt::Debug> fmt::Debug for ToggleButton<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToggleButton")
            .field("child", &self.child)
            .field("pressed", &self.pressed)
            .field("appearance", &self.appearance)
            .field("disabled", &self.disabled)
            .field("has_on_change", &self.on_change.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl<V: View> View for ToggleButton<V> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        ToggleButtonWidget::<V> {
            pressed: self.pressed,
            appearance: self.appearance.clone(),
            pressable: PressableState::new(self.disabled),
            on_change: self.on_change.clone(),
            _marker: PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        if let Some(text) = &self.label_text {
            let themed = self.themed_label.get_or_init(|| ThemedToggleLabel {
                text: text.clone(),
                pressed: self.pressed,
                appearance: self.appearance.clone(),
                disabled: self.disabled,
            });
            children.child(themed);
        } else {
            children.child(&self.child);
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct ThemedToggleLabel {
    text: String,
    pressed: bool,
    appearance: ToggleButtonAppearance,
    disabled: bool,
}

impl View for ThemedToggleLabel {
    type ChildData = ();

    fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        let initial_version = ctx
            .context()
            .resource::<TextEngine>()
            .map(|engine| engine.version());
        ThemedToggleLabelWidget {
            text: self.text.clone(),
            pressed: self.pressed,
            appearance: self.appearance.clone(),
            disabled: self.disabled,
            font_version: Mutex::new(initial_version),
        }
    }
}

struct ThemedToggleLabelWidget {
    text: String,
    pressed: bool,
    appearance: ToggleButtonAppearance,
    disabled: bool,
    font_version: Mutex<Option<(u64, u64)>>,
}

impl ThemedToggleLabelWidget {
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

impl Widget for ThemedToggleLabelWidget {
    type V = ThemedToggleLabel;

    fn update(&mut self, view: &Self::V, ctx: &mut Context<'_>) -> Dirty {
        let font_changed = self.check_font_generation(ctx);
        let text_changed = self.text != view.text;
        let visual_changed = self.pressed != view.pressed
            || self.appearance != view.appearance
            || self.disabled != view.disabled;
        self.text.clone_from(&view.text);
        self.pressed = view.pressed;
        self.appearance = view.appearance.clone();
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
        let style = self.appearance.resolve(ctx);
        let fg = if self.disabled {
            style.disabled_foreground
        } else if self.pressed {
            style.foreground_on
        } else {
            style.foreground_off
        };
        let visual = TextVisual::new(self.text.clone())
            .style(control_text_style(fg).font_weight(FontWeight::MEDIUM))
            .wrap(TextWrap::NoWrap);
        let mut draw = Draw::default();
        visual.paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        draw
    }
}

struct ToggleButtonWidget<V: View> {
    pressed: bool,
    appearance: ToggleButtonAppearance,
    pressable: PressableState,
    on_change: Option<SharedCallback<bool>>,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View> ToggleButtonWidget<V> {
    fn resolved_shape(&self, style: ToggleButtonStyle) -> ShapeStyle {
        let state = self.pressable.click_state();
        let fill = if state.disabled {
            style.disabled_background
        } else if self.pressed {
            if state.pressed {
                style.active_background_on
            } else if state.hovered {
                style.hover_background_on
            } else {
                style.background_on
            }
        } else if state.pressed {
            style.active_background_off
        } else if state.hovered {
            style.hover_background_off
        } else {
            style.background_off
        };

        let mut shape = ShapeStyle::rounded_corners(style.radius).fill(fill);
        if state.focus_visible {
            shape = shape.stroke(FOCUS_RING_WIDTH, style.focus_ring_color);
        } else {
            let bw = sanitize_non_negative(style.border_width);
            if bw > 0.0 {
                let border_color = if state.disabled {
                    style.border_color_off
                } else if self.pressed {
                    if state.hovered || state.pressed {
                        style.hover_border_color_on
                    } else {
                        style.border_color_on
                    }
                } else if state.hovered || state.pressed {
                    style.hover_border_color_off
                } else {
                    style.border_color_off
                };
                if !border_color.is_transparent() {
                    shape = shape.stroke(bw, border_color);
                }
            }
        }
        shape
    }
}

impl<V: View> Widget for ToggleButtonWidget<V> {
    type V = ToggleButton<V>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let layout_changed =
            self.appearance.layout_style().padding != view.appearance.layout_style().padding;
        let render_changed = self.appearance != view.appearance || self.pressed != view.pressed;
        self.pressed = view.pressed;
        self.appearance = view.appearance.clone();
        self.on_change = view.on_change.clone();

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
        let shape = ShapeStyle::rounded_corners(self.appearance.layout_style().radius);
        let next = !self.pressed;
        let on_change = &self.on_change;
        self.pressable.handle_input(
            event,
            |ray| shape.hit_test(bounds, ray, ctx),
            || {
                if let Some(cb) = on_change {
                    cb(next);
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
        ShapeStyle::rounded_corners(self.appearance.layout_style().radius)
            .hit_test(bounds, ray, ctx)
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let padding = self.appearance.layout_style().padding;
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
        let padding = self.appearance.layout_style().padding;
        let inner = padding.deflate_bounds(bounds);
        let child_constraints =
            Constraints::new([0.0, inner.x], [0.0, inner.y], [0.0, inner.z]);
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
        let style = self.appearance.resolve(ctx);
        self.resolved_shape(style)
            .paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        draw
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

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
    fn toggle_button_pointer_click_keyboard_and_on_off_visuals() {
        let emitted = Arc::new(Mutex::new(Vec::new()));
        let make = |pressed: bool| {
            let emitted_c = Arc::clone(&emitted);
            ToggleButton::new("Bold", pressed)
                .key(4)
                .label("bold-toggle")
                .on_change(move |next| emitted_c.lock().expect("lock").push(next))
        };

        let off = make(false);
        assert_eq!(View::key(&off), Some(4));
        assert_eq!(View::label(&off), Some("bold-toggle"));
        assert!(format!("{off:?}").contains("ToggleButton"));

        let (mut tree, mut services, env) = setup_tree(&off, Bounds::xy(84.0, 32.0));
        let off_scene = render::render(&mut tree, env, &mut services).expect("render off");
        let off_fill_tex = off_scene.phases[0].objects[0].texture;

        // Pointer click emits true.
        let mut device = DeviceEventState::default();
        click_at(&mut device, &mut tree, [42.0, 16.0], env, &mut services);
        assert_eq!(*emitted.lock().expect("lock"), vec![true]);

        // Update to pressed=true -> fill color changes to accent ON styling.
        tree.update(&make(true), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let on_scene = render::render(&mut tree, env, &mut services).expect("render on");
        let on_fill_tex = on_scene.phases[0].objects[0].texture;
        assert_ne!(
            on_fill_tex, off_fill_tex,
            "ON toggle state must paint a distinct fill texture from OFF"
        );

        // Tab focuses the toggle button (focus_visible = true).
        let tab = key_event(
            Key::Named(NamedKey::Tab),
            ElementState::Pressed(1),
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &tab, env, &mut services);

        // Ctrl+Enter must be ignored (command-modifier guard).
        let ctrl_enter = key_event(
            Key::Named(NamedKey::Enter),
            ElementState::Pressed(1),
            Modifiers::CONTROL,
        );
        let _ = input::input(&mut tree, &ctrl_enter, env, &mut services);
        assert_eq!(*emitted.lock().expect("lock"), vec![true]);

        // Plain Enter emits false.
        let enter = key_event(
            Key::Named(NamedKey::Enter),
            ElementState::Pressed(1),
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &enter, env, &mut services);
        assert_eq!(*emitted.lock().expect("lock"), vec![true, false]);

        // Space press+release emits false again (still controlled pressed=true).
        let space_down = key_event(
            Key::Character(" ".into()),
            ElementState::Pressed(1),
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &space_down, env, &mut services);
        let space_up = key_event(
            Key::Character(" ".into()),
            ElementState::Released(1),
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &space_up, env, &mut services);
        assert_eq!(*emitted.lock().expect("lock"), vec![true, false, false]);
    }

    #[test]
    fn disabled_and_label_foreground_sync_order_and_with_child() {
        let light = ControlPalette::light();
        let expected_text = |label: &str, color: Color| {
            Text::new(label)
                .style(control_text_style(color).font_weight(FontWeight::MEDIUM))
                .wrap(TextWrap::NoWrap)
        };

        let off_light = ToggleButton::new("Grid", false).palette(&light);
        assert_eq!(off_light.child, expected_text("Grid", light.text));

        let on_light = ToggleButton::new("Grid", true).palette(&light);
        assert_eq!(on_light.child, expected_text("Grid", light.text_on_accent));

        // Builder order between `.palette(...)` and `.disabled(...)` is commutative.
        let dis_a = ToggleButton::new("Grid", true).palette(&light).disabled(true);
        let dis_b = ToggleButton::new("Grid", true).disabled(true).palette(&light);
        assert_eq!(dis_a.child, expected_text("Grid", light.disabled_fg));
        assert_eq!(dis_b.child, expected_text("Grid", light.disabled_fg));

        // Disabled ignores pointer and keyboard input.
        let emitted = Arc::new(Mutex::new(Vec::new()));
        let emitted_c = Arc::clone(&emitted);
        let disabled = ToggleButton::new("Muted", false)
            .disabled(true)
            .on_change(move |v| emitted_c.lock().expect("lock").push(v));
        let (mut tree, mut services, env) = setup_tree(&disabled, Bounds::xy(80.0, 32.0));
        let mut device = DeviceEventState::default();
        click_at(&mut device, &mut tree, [40.0, 16.0], env, &mut services);
        let tab = key_event(
            Key::Named(NamedKey::Tab),
            ElementState::Pressed(1),
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &tab, env, &mut services);
        let enter = key_event(
            Key::Named(NamedKey::Enter),
            ElementState::Pressed(1),
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &enter, env, &mut services);
        assert!(emitted.lock().expect("lock").is_empty());

        // Custom child keeps its own color untouched and still toggles.
        let custom_emitted = Arc::new(Mutex::new(Vec::new()));
        let custom_c = Arc::clone(&custom_emitted);
        let custom_child = Text::new("Icon").color(Color::from_hex(0xFF_00_AA));
        let custom = ToggleButton::with_child(custom_child.clone(), true)
            .palette(&light)
            .on_change(move |v| custom_c.lock().expect("lock").push(v));
        assert_eq!(custom.child, custom_child);

        let (mut c_tree, mut c_services, c_env) = setup_tree(&custom, Bounds::xy(80.0, 32.0));
        click_at(&mut device, &mut c_tree, [40.0, 16.0], c_env, &mut c_services);
        assert_eq!(*custom_emitted.lock().expect("lock"), vec![false]);
    }

    #[test]
    fn toggle_button_inherits_provided_control_palette_and_respects_explicit_override() {
        use std::path::Path;

        use matcha_better_tree::provide::Provide;

        use crate::model::{GenericFamily, TextEngine};

        let setup_with_font = |view: &Provide<ControlPalette, ToggleButton<Text>>| {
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
            layout::layout(&mut tree, Bounds::xy(100.0, 32.0), env, &mut services);
            (tree, services, env)
        };

        let dark = ControlPalette::dark();
        let light = ControlPalette::light();

        let make_inherited = || ToggleButton::new("Bold", false);
        let (mut tree, mut services, env) = setup_with_font(&Provide::new(dark, make_inherited()));
        let dark_textures: Vec<_> = render::render(&mut tree, env, &mut services)
            .expect("dark")
            .phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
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
        assert_ne!(light_textures[0], dark_textures[0], "fill must update");
        assert_ne!(light_textures[1], dark_textures[1], "border must update");
        assert_ne!(light_textures[2], dark_textures[2], "label must update");

        let make_explicit = || ToggleButton::new("Bold", false).palette(&dark);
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
        assert_eq!(ov_1, ov_2, "explicit .palette() must override Provide");
    }
}
