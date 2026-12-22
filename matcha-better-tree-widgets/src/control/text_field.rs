//! Styled text-input control ([`TextField`] and [`TextFieldStyle`]).
//!
//! `TextField` wraps [`TextInput`] directly in a reactive rounded input box. All text editing,
//! selection, clipboard, caret blinking, and IME logic stays in [`TextInput`] as the single
//! source of truth; the enclosing box listens for hover and descendant focus transitions
//! directly so border state updates without rebuilding the parent component. Pair `TextField`
//! with [`super::Field`] when a form label, required indicator, or helper/error caption is
//! needed.

use std::fmt;
use std::sync::{Arc, OnceLock};

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, CursorIcon, Dirty, Draw, FocusPolicy, HitPolicy, LayoutEffect, MeasureChildren,
    MouseRay, View, Widget, WidgetEvent,
};
use nalgebra::{Matrix4, Vector3};

use crate::function::{SharedCallback, TextInput, TextState};
use crate::metrics::{EdgeInsets, sanitize_measured, sanitize_non_negative};
use crate::model::{Color, CornerRadius, PaintSink, ShapeStyle, TextStyle, Visual};

use super::style::{ControlPalette, control_text_style};

const DEFAULT_PREFERRED_WIDTH: f32 = 200.0;

/// Visual, spacing, and typography styling descriptor for [`TextField`].
#[derive(Debug, Clone, PartialEq)]
pub struct TextFieldStyle {
    /// Input box fill color when enabled.
    pub background: Color,
    /// Input box fill color when disabled.
    pub disabled_background: Color,
    /// Resting input box border color.
    pub border_color: Color,
    /// Input box border color while hovered (unfocused and valid).
    pub hover_border_color: Color,
    /// Input box border color while focused (valid).
    pub focused_border_color: Color,
    /// Input box border color when [`TextField::invalid`] is `true`.
    pub error_border_color: Color,
    /// Resting and hovered border thickness in logical pixels.
    pub border_width: f32,
    /// Border thickness in logical pixels while focused.
    pub focused_border_width: f32,
    /// Corner radii of the input box.
    pub radius: CornerRadius,
    /// Inner padding between the input box border and the [`TextInput`] text area.
    pub padding: EdgeInsets,
    /// Base typography for entered text.
    pub text_style: TextStyle,
    /// Foreground color applied to entered text when disabled.
    pub disabled_text_color: Color,
    /// Foreground color for placeholder text.
    pub placeholder_color: Color,
    /// Background highlight color for selected text and active IME clauses.
    pub selection_color: Color,
    /// Foreground color of the editing caret.
    pub caret_color: Color,
}

impl TextFieldStyle {
    /// Constructs a [`TextFieldStyle`] derived from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            background: palette.well,
            disabled_background: palette.disabled_bg,
            border_color: palette.border,
            hover_border_color: palette.border_strong,
            focused_border_color: palette.accent,
            error_border_color: palette.danger,
            border_width: 1.0,
            focused_border_width: 2.0,
            radius: CornerRadius::all(6.0),
            padding: EdgeInsets::symmetric(10.0, 8.0),
            text_style: control_text_style(palette.text),
            disabled_text_color: palette.disabled_fg,
            placeholder_color: palette.text_muted,
            selection_color: palette.accent.with_alpha(0.35),
            caret_color: palette.accent,
        }
    }
}

impl Default for TextFieldStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::default())
    }
}

#[derive(Debug, Clone)]
enum TextFieldSource {
    Initial(String),
    Controlled(String),
    Shared(TextState),
}

#[derive(Debug, Clone, PartialEq)]
enum TextFieldAppearance {
    Inherited,
    Explicit(Box<TextFieldStyle>),
}

impl TextFieldAppearance {
    #[must_use]
    fn layout_padding(&self) -> EdgeInsets {
        match self {
            Self::Inherited => TextFieldStyle::default().padding,
            Self::Explicit(style) => style.padding,
        }
    }

    #[must_use]
    fn layout_radius(&self) -> CornerRadius {
        match self {
            Self::Inherited => TextFieldStyle::default().radius,
            Self::Explicit(style) => style.radius,
        }
    }

    #[must_use]
    fn resolve_chrome(&self, disabled: bool, invalid: bool, ctx: &mut Context<'_>) -> BoxChrome {
        match self {
            Self::Inherited => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                BoxChrome::from_style(&TextFieldStyle::from_palette(&palette), disabled, invalid)
            }
            Self::Explicit(style) => BoxChrome::from_style(style, disabled, invalid),
        }
    }
}

/// Styled text-input [`View`] wrapping [`TextInput`] in a reactive rounded box.
///
/// Supports uncontrolled ([`Self::new`] / [`Self::initial_value`]), controlled
/// ([`Self::value`]), and shared single-source-of-truth ([`Self::with_state`]) modes.
pub struct TextField {
    source: TextFieldSource,
    placeholder: String,
    multiline: bool,
    disabled: bool,
    read_only: bool,
    invalid: bool,
    appearance: TextFieldAppearance,
    on_change: Option<SharedCallback<String>>,
    on_submit: Option<SharedCallback<String>>,
    key: Option<u64>,
    label: Option<String>,
    input: OnceLock<TextInput>,
}

impl Clone for TextField {
    fn clone(&self) -> Self {
        Self {
            source: self.source.clone(),
            placeholder: self.placeholder.clone(),
            multiline: self.multiline,
            disabled: self.disabled,
            read_only: self.read_only,
            invalid: self.invalid,
            appearance: self.appearance.clone(),
            on_change: self.on_change.clone(),
            on_submit: self.on_submit.clone(),
            key: self.key,
            label: self.label.clone(),
            input: OnceLock::new(),
        }
    }
}

impl fmt::Debug for TextField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextField")
            .field("source", &self.source)
            .field("placeholder", &self.placeholder)
            .field("multiline", &self.multiline)
            .field("disabled", &self.disabled)
            .field("read_only", &self.read_only)
            .field("invalid", &self.invalid)
            .field("appearance", &self.appearance)
            .field("has_on_change", &self.on_change.is_some())
            .field("has_on_submit", &self.on_submit.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish()
    }
}

impl Default for TextField {
    fn default() -> Self {
        Self::new()
    }
}

impl TextField {
    /// Creates an uncontrolled `TextField` initialized with an empty string.
    ///
    /// Chain [`Self::initial_value`] for a non-empty uncontrolled default, or [`Self::value`]
    /// with [`Self::on_change`] for controlled synchronization.
    #[must_use]
    pub fn new() -> Self {
        Self::from_source(TextFieldSource::Initial(String::new()))
    }

    /// Creates a `TextField` bound to a shared [`TextState`] single source of truth.
    #[must_use]
    pub fn with_state(state: TextState) -> Self {
        Self::from_source(TextFieldSource::Shared(state))
    }

    #[must_use]
    fn from_source(source: TextFieldSource) -> Self {
        Self {
            source,
            placeholder: String::new(),
            multiline: false,
            disabled: false,
            read_only: false,
            invalid: false,
            appearance: TextFieldAppearance::Inherited,
            on_change: None,
            on_submit: None,
            key: None,
            label: None,
            input: OnceLock::new(),
        }
    }

    /// Configures declarative controlled value synchronization on every view update.
    #[must_use]
    pub fn value(mut self, value: impl Into<String>) -> Self {
        let _ = self.input.take();
        self.source = TextFieldSource::Controlled(value.into());
        self
    }

    /// Configures uncontrolled editing starting with `value` on initial widget build.
    #[must_use]
    pub fn initial_value(mut self, value: impl Into<String>) -> Self {
        let _ = self.input.take();
        self.source = TextFieldSource::Initial(value.into());
        self
    }

    /// Sets placeholder text rendered when both the buffer and IME preedit are empty.
    #[must_use]
    pub fn placeholder(mut self, placeholder: impl Into<String>) -> Self {
        let _ = self.input.take();
        self.placeholder = placeholder.into();
        self
    }

    /// Enables or disables multiline editing and soft line wrapping (default `false`).
    #[must_use]
    pub fn multiline(mut self, multiline: bool) -> Self {
        let _ = self.input.take();
        self.multiline = multiline;
        self
    }

    /// Disables focus participation, pointer/keyboard editing, and IME (default `false`).
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        let _ = self.input.take();
        self.disabled = disabled;
        self
    }

    /// Enables or disables read-only mode (default `false`).
    #[must_use]
    pub fn read_only(mut self, read_only: bool) -> Self {
        let _ = self.input.take();
        self.read_only = read_only;
        self
    }

    /// Marks the input box as invalid, rendering [`TextFieldStyle::error_border_color`]
    /// when enabled (default `false`).
    #[must_use]
    pub fn invalid(mut self, invalid: bool) -> Self {
        let _ = self.input.take();
        self.invalid = invalid;
        self
    }

    /// Replaces the [`TextFieldStyle`].
    #[must_use]
    pub fn style(mut self, style: TextFieldStyle) -> Self {
        let _ = self.input.take();
        self.appearance = TextFieldAppearance::Explicit(Box::new(style));
        self
    }

    /// Derives the [`TextFieldStyle`] from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(TextFieldStyle::from_palette(palette))
    }

    /// Registers a callback invoked with the updated text whenever user input edits the field.
    #[must_use]
    pub fn on_change(
        mut self,
        callback: impl Fn(String) + utils::MaybeSendSync + 'static,
    ) -> Self {
        let _ = self.input.take();
        self.on_change = Some(Arc::new(callback));
        self
    }

    /// Registers a callback invoked on non-composing `Enter` in single-line mode.
    #[must_use]
    pub fn on_submit(
        mut self,
        callback: impl Fn(String) + utils::MaybeSendSync + 'static,
    ) -> Self {
        let _ = self.input.take();
        self.on_submit = Some(Arc::new(callback));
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

    #[must_use]
    fn build_input(&self) -> TextInput {
        let mut input = match &self.source {
            TextFieldSource::Initial(initial) => TextInput::new(initial.clone()),
            TextFieldSource::Controlled(value) => TextInput::new("").value(value.clone()),
            TextFieldSource::Shared(state) => TextInput::with_state(state.clone()),
        };

        input = input
            .multiline(self.multiline)
            .disabled(self.disabled)
            .read_only(self.read_only)
            .placeholder(self.placeholder.clone());

        match &self.appearance {
            TextFieldAppearance::Inherited => {
                let base = TextFieldStyle::default();
                let text_style = if self.disabled {
                    base.text_style.color(base.disabled_text_color)
                } else {
                    base.text_style
                };
                input = input
                    .style(text_style)
                    .placeholder_color(base.placeholder_color)
                    .selection_color(base.selection_color)
                    .caret_color(base.caret_color)
                    .color_resolver(if self.disabled {
                        |ctx, colors| {
                            let palette = ctx
                                .inherited::<ControlPalette>()
                                .map_or_else(ControlPalette::default, |p| *p);
                            let style = TextFieldStyle::from_palette(&palette);
                            colors.text = style.disabled_text_color;
                            colors.placeholder = style.placeholder_color;
                            colors.selection = style.selection_color;
                            colors.caret = style.caret_color;
                        }
                    } else {
                        |ctx, colors| {
                            let palette = ctx
                                .inherited::<ControlPalette>()
                                .map_or_else(ControlPalette::default, |p| *p);
                            let style = TextFieldStyle::from_palette(&palette);
                            colors.text = style.text_style.text_color();
                            colors.placeholder = style.placeholder_color;
                            colors.selection = style.selection_color;
                            colors.caret = style.caret_color;
                        }
                    });
            }
            TextFieldAppearance::Explicit(style) => {
                let text_style = if self.disabled {
                    style.text_style.clone().color(style.disabled_text_color)
                } else {
                    style.text_style.clone()
                };
                input = input
                    .placeholder_color(style.placeholder_color)
                    .style(text_style)
                    .selection_color(style.selection_color)
                    .caret_color(style.caret_color);
            }
        }

        if let Some(cb) = &self.on_change {
            let cb = Arc::clone(cb);
            input = input.on_change(move |text| cb(text));
        }
        if let Some(cb) = &self.on_submit {
            let cb = Arc::clone(cb);
            input = input.on_submit(move |text| cb(text));
        }

        input
    }
}

impl View for TextField {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        TextFieldWidget {
            appearance: self.appearance.clone(),
            disabled: self.disabled,
            invalid: self.invalid,
            hovered: false,
            focused: false,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        let input = self.input.get_or_init(|| self.build_input());
        children.child(input);
    }
}

/// Pure chrome parameters used by [`TextFieldWidget`] to resolve its border and fill.
#[derive(Debug, Clone, Copy, PartialEq)]
struct BoxChrome {
    background: Color,
    disabled_background: Color,
    border_color: Color,
    hover_border_color: Color,
    focused_border_color: Color,
    error_border_color: Color,
    border_width: f32,
    focused_border_width: f32,
    radius: CornerRadius,
    disabled: bool,
    invalid: bool,
}

impl BoxChrome {
    #[must_use]
    fn from_style(style: &TextFieldStyle, disabled: bool, invalid: bool) -> Self {
        Self {
            background: style.background,
            disabled_background: style.disabled_background,
            border_color: style.border_color,
            hover_border_color: style.hover_border_color,
            focused_border_color: style.focused_border_color,
            error_border_color: style.error_border_color,
            border_width: sanitize_non_negative(style.border_width),
            focused_border_width: sanitize_non_negative(style.focused_border_width),
            radius: style.radius,
            disabled,
            invalid,
        }
    }

    #[must_use]
    fn resolve_shape(&self, hovered: bool, focused: bool) -> ShapeStyle {
        let bg = if self.disabled {
            self.disabled_background
        } else {
            self.background
        };
        let border_color = if self.disabled {
            self.border_color
        } else if self.invalid {
            self.error_border_color
        } else if focused {
            self.focused_border_color
        } else if hovered {
            self.hover_border_color
        } else {
            self.border_color
        };
        let border_width = if !self.disabled && focused {
            self.focused_border_width
        } else {
            self.border_width
        };

        let mut shape = ShapeStyle::rounded_corners(self.radius).fill(bg);
        if border_width > 0.0 {
            shape = shape.stroke(border_width, border_color);
        }
        shape
    }
}

struct TextFieldWidget {
    appearance: TextFieldAppearance,
    disabled: bool,
    invalid: bool,
    hovered: bool,
    focused: bool,
}

impl Widget for TextFieldWidget {
    type V = TextField;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let padding_changed = self.appearance.layout_padding() != view.appearance.layout_padding();
        let render_changed = self.appearance != view.appearance
            || self.disabled != view.disabled
            || self.invalid != view.invalid;
        self.appearance = view.appearance.clone();
        self.disabled = view.disabled;
        self.invalid = view.invalid;

        let mut dirty = Dirty::empty();
        if padding_changed {
            dirty |= Dirty::LAYOUT | Dirty::RENDER;
        } else if render_changed {
            dirty |= Dirty::RENDER;
        }
        dirty
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::OPAQUE
    }

    fn focus_policy(&self) -> FocusPolicy {
        if self.disabled {
            FocusPolicy::None
        } else {
            FocusPolicy::Delegate
        }
    }

    fn cursor(&self, _bounds: Bounds, _ray: MouseRay, _ctx: &mut Context<'_>) -> Option<CursorIcon> {
        if self.disabled {
            None
        } else {
            Some(CursorIcon::Text)
        }
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> bool {
        ShapeStyle::rounded_corners(self.appearance.layout_radius()).hit_test(bounds, ray, ctx)
    }

    fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
        match event {
            WidgetEvent::HoverChanged(presence) => {
                let next = presence.is_within();
                if self.hovered != next {
                    self.hovered = next;
                    if !self.disabled {
                        return Dirty::RENDER;
                    }
                }
                Dirty::empty()
            }
            WidgetEvent::FocusChanged { presence, .. } => {
                let next = presence.is_within();
                if self.focused != next {
                    self.focused = next;
                    if !self.disabled {
                        return Dirty::RENDER;
                    }
                }
                Dirty::empty()
            }
            WidgetEvent::ActiveChanged(_) | WidgetEvent::CaptureLost => Dirty::empty(),
        }
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let padding = self.appearance.layout_padding();
        let inner_constraints = padding.deflate_constraints(constraints);
        let mut child_m = Measured::default();
        let mut seen = false;
        children.for_each(|_, mut child| {
            let m = child.measure(inner_constraints, ctx);
            if !seen {
                seen = true;
                child_m = m;
            }
        });
        let inflated = padding.inflate_measured(child_m);
        sanitize_measured(
            inflated.min,
            Bounds::new(
                inflated.preferred.x.max(DEFAULT_PREFERRED_WIDTH),
                inflated.preferred.y,
                inflated.preferred.z,
            ),
            inflated.max,
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let padding = self.appearance.layout_padding();
        let inner_bounds = padding.deflate_bounds(bounds);
        let affine =
            Matrix4::new_translation(&Vector3::new(padding.left(), padding.top(), 0.0));
        children.for_each(|_, mut child| {
            child.layout(
                Position {
                    bounds: inner_bounds,
                    affine,
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        let chrome = self
            .appearance
            .resolve_chrome(self.disabled, self.invalid, ctx);
        chrome
            .resolve_shape(self.hovered, self.focused)
            .paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        draw
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::sync::Mutex;

    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::pass::{input, layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
    use matcha_window::event::device_event::{
        Code, DeviceEvent, DeviceEventData, DeviceEventState, ElementState, Key, KeyInput,
        KeyboardState, Location, MouseInput, NamedKey,
    };

    use crate::model::{GenericFamily, TextEngine};

    fn test_services() -> Services {
        let mut services = Services::new();
        let font_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../matcha-web/src/assets/NotoSansJP-VF.ttf");
        let engine = if let Ok(bytes) = std::fs::read(&font_path) {
            let engine = TextEngine::empty();
            let count = engine.register_font_bytes(bytes);
            assert!(count > 0);
            assert!(engine.set_generic_family(GenericFamily::SansSerif, "Noto Sans JP"));
            engine
        } else {
            TextEngine::new()
        };
        services.insert_resource(engine);
        services
    }

    fn setup_tree<V: View>(view: &V, bounds: Bounds) -> (Tree, Services, FrameEnv) {
        let env = FrameEnv::default();
        let mut services = test_services();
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
        let mv = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position: pos }),
            }))
            .expect("move");
        let _ = input::input(tree, &mv, env, services);

        let down = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Pressed(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("down");
        let _ = input::input(tree, &down, env, services);

        let up = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Released(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("up");
        let _ = input::input(tree, &up, env, services);
    }

    fn press_key(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        code: Code,
        logical_key: Key,
        text: Option<&str>,
        env: FrameEnv,
        services: &mut Services,
    ) {
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
                physical_key: code,
                logical_key,
                text: text.map(str::to_owned),
                location: Location::Standard,
                state: ElementState::Pressed(0),
                repeat: false,
                snapshot: KeyboardState::default(),
            })))
            .expect("key");
        let _ = input::input(tree, &ev, env, services);
    }

    #[test]
    fn shared_state_editing_submit_and_reactive_border_without_parent_rebuild() {
        let state = TextState::with_text("hi");
        let changes = Arc::new(Mutex::new(Vec::<String>::new()));
        let submits = Arc::new(Mutex::new(Vec::<String>::new()));
        let changes_c = Arc::clone(&changes);
        let submits_c = Arc::clone(&submits);

        let field = TextField::with_state(state.clone())
            .placeholder("Type here")
            .on_change(move |s| changes_c.lock().expect("changes").push(s))
            .on_submit(move |s| submits_c.lock().expect("submits").push(s))
            .key(11)
            .label("username-field");

        assert_eq!(View::key(&field), Some(11));
        assert_eq!(View::label(&field), Some("username-field"));
        assert!(format!("{field:?}").contains("TextField"));

        let (mut tree, mut services, env) = setup_tree(&field, Bounds::xy(240.0, 44.0));
        let resting_scene = render::render(&mut tree, env, &mut services).expect("render");
        assert!(
            resting_scene.phases[0].objects.len() >= 2,
            "box fill and border should render"
        );
        let resting_border_tex = resting_scene.phases[0].objects[1].texture;

        let mut device = DeviceEventState::default();
        // Hovering over the input box changes border texture without calling tree.update().
        let mv = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved {
                    position: [40.0, 18.0],
                }),
            }))
            .expect("move");
        let _ = input::input(&mut tree, &mv, env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Text);

        let hover_scene = render::render(&mut tree, env, &mut services).expect("hover render");
        let hover_border_tex = hover_scene.phases[0].objects[1].texture;
        assert_ne!(
            hover_border_tex, resting_border_tex,
            "hovering TextField should repaint border without parent rebuild"
        );

        // Clicking inside TextInput focuses it -> enclosing box receives descendant focus!
        click_at(&mut device, &mut tree, [40.0, 18.0], env, &mut services);
        let focused_scene = render::render(&mut tree, env, &mut services).expect("focus render");
        let focused_border_tex = focused_scene.phases[0].objects[1].texture;
        assert_ne!(
            focused_border_tex, hover_border_tex,
            "focusing TextInput should repaint outer box with focused border color"
        );

        // Typing updates shared TextState and invokes on_change; Enter invokes on_submit.
        press_key(
            &mut device,
            &mut tree,
            Code::KeyA,
            Key::Character("!".into()),
            Some("!"),
            env,
            &mut services,
        );
        press_key(
            &mut device,
            &mut tree,
            Code::Enter,
            Key::Named(NamedKey::Enter),
            None,
            env,
            &mut services,
        );

        assert_eq!(state.text(), "hi!");
        assert_eq!(*changes.lock().expect("changes"), vec![String::from("hi!")]);
        assert_eq!(*submits.lock().expect("submits"), vec![String::from("hi!")]);
    }

    #[test]
    fn invalid_flag_paints_error_border_and_preserves_uncontrolled_text_and_focus() {
        let initial_field = TextField::new().initial_value("abc");
        let (mut tree, mut services, env) = setup_tree(&initial_field, Bounds::xy(260.0, 44.0));
        let mut device = DeviceEventState::default();

        // Tab focuses the inner TextInput.
        press_key(
            &mut device,
            &mut tree,
            Code::Tab,
            Key::Named(NamedKey::Tab),
            None,
            env,
            &mut services,
        );
        // Type 'd' into uncontrolled buffer -> "abcd".
        press_key(
            &mut device,
            &mut tree,
            Code::KeyD,
            Key::Character("d".into()),
            Some("d"),
            env,
            &mut services,
        );
        layout::layout(&mut tree, Bounds::xy(260.0, 44.0), env, &mut services);
        let valid_scene = render::render(&mut tree, env, &mut services).expect("render valid");
        let valid_border_tex = valid_scene.phases[0].objects[1].texture;

        // Toggle invalid(true): border switches to error_border_color while keeping focus & buffer.
        let observed = Arc::new(Mutex::new(Vec::<String>::new()));
        let observed_c = Arc::clone(&observed);
        let invalid_field = TextField::new()
            .initial_value("SHOULD_NOT_OVERWRITE")
            .invalid(true)
            .on_change(move |s| observed_c.lock().expect("obs").push(s));

        tree.update(&invalid_field, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(260.0, 44.0), env, &mut services);
        let _ = input::sync_input_state(&mut tree, env, &mut services);

        let invalid_scene = render::render(&mut tree, env, &mut services).expect("render invalid");
        assert_ne!(
            invalid_scene.phases[0].objects[1].texture, valid_border_tex,
            "invalid(true) should repaint border with error_border_color"
        );

        // Continue typing without re-focusing: proves focus and uncontrolled buffer ("abcd") survived!
        press_key(
            &mut device,
            &mut tree,
            Code::KeyE,
            Key::Character("e".into()),
            Some("e"),
            env,
            &mut services,
        );
        assert_eq!(*observed.lock().expect("obs"), vec![String::from("abcde")]);
    }

    #[test]
    fn controlled_mode_read_only_and_disabled_behave_correctly() {
        let state_changes = Arc::new(Mutex::new(Vec::<String>::new()));
        let sc = Arc::clone(&state_changes);
        let controlled = TextField::new()
            .value("hello")
            .on_change(move |s| sc.lock().expect("sc").push(s));

        let (mut tree, mut services, env) = setup_tree(&controlled, Bounds::xy(240.0, 44.0));
        let mut device = DeviceEventState::default();

        press_key(
            &mut device,
            &mut tree,
            Code::Tab,
            Key::Named(NamedKey::Tab),
            None,
            env,
            &mut services,
        );
        press_key(
            &mut device,
            &mut tree,
            Code::KeyX,
            Key::Character("x".into()),
            Some("x"),
            env,
            &mut services,
        );
        assert_eq!(
            *state_changes.lock().expect("sc"),
            vec![String::from("hellox")]
        );

        // Read-only ignores edits.
        let ro_changes = Arc::new(Mutex::new(Vec::<String>::new()));
        let rc = Arc::clone(&ro_changes);
        let read_only = TextField::new()
            .value("locked")
            .read_only(true)
            .on_change(move |s| rc.lock().expect("rc").push(s));
        tree.update(&read_only, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(240.0, 44.0), env, &mut services);
        let _ = input::sync_input_state(&mut tree, env, &mut services);

        press_key(
            &mut device,
            &mut tree,
            Code::KeyY,
            Key::Character("y".into()),
            Some("y"),
            env,
            &mut services,
        );
        assert!(ro_changes.lock().expect("rc").is_empty());

        // Disabled suppresses cursor override and focus/editing.
        let disabled = TextField::new().value("off").disabled(true);
        let (mut tree_d, mut services_d, env_d) = setup_tree(&disabled, Bounds::xy(240.0, 44.0));
        let mv = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved {
                    position: [40.0, 18.0],
                }),
            }))
            .expect("move");
        let _ = input::input(&mut tree_d, &mv, env_d, &mut services_d);
        assert_eq!(services_d.cursor_icon(), CursorIcon::Default);
    }

    #[test]
    fn builder_mutation_after_mount_invalidates_cache_and_palette_dims_disabled() {
        let light = ControlPalette::light();
        let expected_style = TextFieldStyle::from_palette(&light);
        let themed = TextField::new().value("hello").palette(&light);
        assert_eq!(
            themed.appearance,
            TextFieldAppearance::Explicit(Box::new(expected_style.clone()))
        );
        assert_eq!(expected_style.disabled_text_color, light.disabled_fg);

        let (mut tree, mut services, env) = setup_tree(&themed, Bounds::xy(240.0, 44.0));
        let initial_scene = render::render(&mut tree, env, &mut services).expect("initial render");
        let initial_border_tex = initial_scene.phases[0].objects[1].texture;

        // Mutating an already-mounted TextField via builder methods must update border & inner TextInput.
        let invalid = themed.invalid(true);
        tree.update(&invalid, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(240.0, 44.0), env, &mut services);
        let error_scene = render::render(&mut tree, env, &mut services).expect("error render");
        assert_ne!(
            error_scene.phases[0].objects[1].texture, initial_border_tex,
            "invalid(true) should repaint border color"
        );

        // Disabling applies disabled_text_color to the inner TextInput cleanly.
        let disabled = invalid.disabled(true);
        let disabled_chrome = BoxChrome::from_style(&expected_style, disabled.disabled, disabled.invalid);
        assert!(disabled_chrome.disabled);
        assert_eq!(disabled_chrome.disabled_background, light.disabled_bg);
        tree.update(&disabled, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(240.0, 44.0), env, &mut services);
        let disabled_scene = render::render(&mut tree, env, &mut services).expect("disabled render");
        assert_ne!(
            disabled_scene.phases[0].objects[2].texture,
            initial_scene.phases[0].objects[2].texture,
            "disabled_text_color should repaint inner TextInput text"
        );
    }

    #[test]
    fn clicking_padding_focuses_text_input_without_blur_flicker_and_skips_disabled() {
        use crate::function::{FocusChange, KeyArea};
        use matcha_better_tree::widget::Presence;

        let state = TextState::with_text("abc");
        let events = Arc::new(Mutex::new(Vec::<FocusChange>::new()));
        let events_c = Arc::clone(&events);

        // Wrap TextField in a passive KeyArea to observe every descendant focus transition.
        let view = KeyArea::new(TextField::with_state(state.clone()))
            .hit_policy(HitPolicy::PASSTHROUGH)
            .focus_policy(FocusPolicy::None)
            .on_focus_change(move |fc| events_c.lock().expect("events").push(fc));

        let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(240.0, 44.0));
        let mut device = DeviceEventState::default();

        // Default padding is EdgeInsets::symmetric(10.0, 8.0), so [3.0, 3.0] hits the
        // outer TextField padding rather than the inner TextInput.
        click_at(&mut device, &mut tree, [3.0, 3.0], env, &mut services);
        assert_eq!(
            events.lock().expect("events").len(),
            1,
            "clicking padding must focus inner TextInput"
        );
        assert_eq!(events.lock().expect("events")[0].presence, Presence::Descendant);

        press_key(
            &mut device,
            &mut tree,
            Code::KeyD,
            Key::Character("d".into()),
            Some("d"),
            env,
            &mut services,
        );
        assert_eq!(state.text(), "abcd");

        // Clicking padding while TextInput is ALREADY focused must produce ZERO FocusChanged(None)
        // blur flicker and keep focus cleanly.
        events.lock().expect("events").clear();
        click_at(&mut device, &mut tree, [4.0, 4.0], env, &mut services);
        assert!(
            events.lock().expect("events").is_empty(),
            "clicking padding while already focused must produce zero FocusChanged events (got {:?})",
            *events.lock().expect("events")
        );

        press_key(
            &mut device,
            &mut tree,
            Code::KeyE,
            Key::Character("e".into()),
            Some("e"),
            env,
            &mut services,
        );
        assert_eq!(state.text(), "abcde");

        // Clicking a disabled TextField (padding or interior) must not focus it.
        let disabled_state = TextState::with_text("off");
        let disabled_events = Arc::new(Mutex::new(Vec::<FocusChange>::new()));
        let disabled_events_c = Arc::clone(&disabled_events);
        let disabled_view = KeyArea::new(TextField::with_state(disabled_state.clone()).disabled(true))
            .hit_policy(HitPolicy::PASSTHROUGH)
            .focus_policy(FocusPolicy::None)
            .on_focus_change(move |fc| disabled_events_c.lock().expect("disabled_events").push(fc));

        let (mut tree_d, mut services_d, env_d) =
            setup_tree(&disabled_view, Bounds::xy(240.0, 44.0));
        click_at(&mut device, &mut tree_d, [3.0, 3.0], env_d, &mut services_d);
        click_at(&mut device, &mut tree_d, [40.0, 18.0], env_d, &mut services_d);
        press_key(
            &mut device,
            &mut tree_d,
            Code::KeyZ,
            Key::Character("z".into()),
            Some("z"),
            env_d,
            &mut services_d,
        );
        assert!(
            disabled_events.lock().expect("disabled_events").is_empty(),
            "clicking disabled TextField must not focus it"
        );
        assert_eq!(disabled_state.text(), "off");
    }

    #[test]
    fn inherits_provided_control_palette_and_respects_explicit_override() {
        use matcha_better_tree::provide::Provide;

        let dark = ControlPalette::dark();
        let light = ControlPalette::light();

        // Inherited TextField (with non-color builder `.placeholder`) follows Provide Dark <-> Light.
        let make_inherited = || TextField::new().value("Hello").placeholder("Enter text");
        let (mut tree, mut services, env) =
            setup_tree(&Provide::new(dark, make_inherited()), Bounds::xy(240.0, 44.0));
        let dark_scene = render::render(&mut tree, env, &mut services).expect("render dark");
        assert!(dark_scene.phases[0].objects.len() >= 3);
        let dark_textures: Vec<_> = dark_scene.phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();

        tree.update(&Provide::new(light, make_inherited()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let light_scene = render::render(&mut tree, env, &mut services).expect("render light");
        let light_textures: Vec<_> = light_scene.phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        assert_ne!(light_textures[0], dark_textures[0], "box fill must update");
        assert_ne!(light_textures[1], dark_textures[1], "box border must update");
        assert_ne!(
            light_textures[2], dark_textures[2],
            "inner TextInput text must update via color_resolver"
        );

        // Toggle back Light -> Dark repaints box fill, border, and inner TextInput text again.
        tree.update(&Provide::new(dark, make_inherited()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let dark_again = render::render(&mut tree, env, &mut services).expect("render dark again");
        assert_ne!(dark_again.phases[0].objects[0].texture, light_textures[0]);
        assert_ne!(dark_again.phases[0].objects[1].texture, light_textures[1]);
        assert_ne!(dark_again.phases[0].objects[2].texture, light_textures[2]);

        // Explicit `.palette(&dark)` overrides ancestor `Provide(light)` and ignores toggles.
        let make_explicit = || TextField::new().value("Hello").palette(&dark);
        let (mut ov_tree, mut ov_services, ov_env) =
            setup_tree(&Provide::new(light, make_explicit()), Bounds::xy(240.0, 44.0));
        let ov_under_light = render::render(&mut ov_tree, ov_env, &mut ov_services).expect("ov1");
        let ov_tex_1: Vec<_> = ov_under_light.phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        ov_tree.update(&Provide::new(dark, make_explicit()), ov_env, &mut ov_services);
        let _ = poll::poll(&mut ov_tree, ov_env, &mut ov_services);
        let ov_under_dark = render::render(&mut ov_tree, ov_env, &mut ov_services).expect("ov2");
        let ov_tex_2: Vec<_> = ov_under_dark.phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        assert_eq!(
            ov_tex_1, ov_tex_2,
            "explicit .palette() must override ancestor Provide<ControlPalette>"
        );
    }
}
