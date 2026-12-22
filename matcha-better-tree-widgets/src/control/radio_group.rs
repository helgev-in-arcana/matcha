//! Radio button group selection control ([`RadioGroup`], [`RadioOption`], and [`RadioGroupStyle`]).
//!
//! `RadioGroup` renders a vertical or horizontal list of mutually exclusive radio indicators
//! paired with text labels. It implements the Active Descendant keyboard model: the group
//! itself is a single [`FocusPolicy::TabStop`] (while enabled with at least one enabled option),
//! navigating across enabled options with arrow keys, `Home`, and `End`, and activating via
//! `Space`, `Enter`, or pointer click. Its retained `Widget` stays private behind [`View::build`].

use std::borrow::Cow;
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, FocusReason, HitPolicy,
    InputEffect, LayoutEffect, MeasureChildren, MouseRay, PointerCapture, PollEffect, PollInfo,
    Presence, Propagation, View, Widget, WidgetEvent,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};
use nalgebra::{Matrix4, Vector3};

use crate::function::SharedCallback;
use crate::metrics::{
    Axis, sanitize_limit, sanitize_measured, sanitize_non_negative, sanitize_range,
};
use crate::model::resources::has_positive_xy;
use crate::model::text::TextContent;
use crate::model::{
    Color, PaintSink, ShapeStyle, TextAlign, TextEngine, TextStyle, TextVisual, TextWrap, Visual,
};

use super::style::{
    ControlPalette, FOCUS_RING_WIDTH, control_text_style, paint_visual_at, resolve_axis_fit,
};

const FOCUS_RING_OUTSET: f32 = 3.0;
const FOCUS_RING_RADIUS: f32 = 6.0;

/// Single selectable option inside a [`RadioGroup`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RadioOption {
    /// Visible label displayed beside the radio indicator.
    pub label: String,
    /// Disables pointer and keyboard selection for this individual option.
    pub disabled: bool,
}

impl RadioOption {
    /// Creates an enabled [`RadioOption`] with `label`.
    #[must_use]
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            disabled: false,
        }
    }

    /// Sets whether this option is individually disabled.
    #[must_use]
    pub const fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }
}

/// Complete visual and spacing styling descriptor for [`RadioGroup`].
#[derive(Debug, Clone, PartialEq)]
pub struct RadioGroupStyle {
    /// Diameter of the outer circular radio indicator in logical pixels (default `18.0`).
    pub indicator_size: f32,
    /// Diameter of the inner selected dot in logical pixels (default `8.0`).
    pub dot_size: f32,
    /// Spacing between adjacent radio options along the group axis (default `10.0`).
    pub item_gap: f32,
    /// Horizontal spacing between the radio indicator and its label (default `8.0`).
    pub label_gap: f32,
    /// Resting fill color of the radio indicator circle.
    pub bg: Color,
    /// Fill color of the radio indicator circle while hovered or pressed.
    pub hover_bg: Color,
    /// Border color of the radio indicator circle when selected or hovered.
    pub selected_border: Color,
    /// Border color of the radio indicator circle when unselected at rest.
    pub border: Color,
    /// Fill color of the inner selection dot while enabled.
    pub dot_color: Color,
    /// Keyboard focus-visible outline ring color.
    pub focus_ring_color: Color,
    /// Indicator fill color when disabled.
    pub disabled_bg: Color,
    /// Indicator border color when disabled.
    pub disabled_border: Color,
    /// Inner selection dot color when disabled.
    pub disabled_dot: Color,
    /// Typography used for enabled option labels.
    pub text_style: TextStyle,
    /// Foreground color used for disabled option labels.
    pub disabled_text_color: Color,
}

impl RadioGroupStyle {
    /// Derives a [`RadioGroupStyle`] from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            indicator_size: 18.0,
            dot_size: 8.0,
            item_gap: 10.0,
            label_gap: 8.0,
            bg: palette.well,
            hover_bg: palette.surface_hover,
            selected_border: palette.accent,
            border: palette.border_strong,
            dot_color: palette.accent,
            focus_ring_color: palette.focus_ring,
            disabled_bg: palette.disabled_bg,
            disabled_border: palette.border,
            disabled_dot: palette.disabled_fg,
            text_style: control_text_style(palette.text),
            disabled_text_color: palette.disabled_fg,
        }
    }
}

impl Default for RadioGroupStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::dark())
    }
}

#[derive(Debug, Clone, PartialEq)]
enum RadioGroupAppearance {
    Inherited,
    Explicit(Box<RadioGroupStyle>),
}

impl RadioGroupAppearance {
    #[must_use]
    fn layout_style(&self) -> Cow<'_, RadioGroupStyle> {
        match self {
            Self::Inherited => Cow::Owned(RadioGroupStyle::default()),
            Self::Explicit(style) => Cow::Borrowed(style.as_ref()),
        }
    }

    #[must_use]
    fn resolve(&self, ctx: &mut Context<'_>) -> Cow<'_, RadioGroupStyle> {
        match self {
            Self::Inherited => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                Cow::Owned(RadioGroupStyle::from_palette(&palette))
            }
            Self::Explicit(style) => Cow::Borrowed(style.as_ref()),
        }
    }
}

/// Controlled single-choice radio group laid out vertically (default) or horizontally.
///
/// The caller owns the authoritative `selected` index; clicking an enabled option or
/// navigating via keyboard emits the newly chosen option index through [`Self::on_change`].
pub struct RadioGroup {
    options: Vec<RadioOption>,
    selected: Option<usize>,
    axis: Axis,
    disabled: bool,
    appearance: RadioGroupAppearance,
    on_change: Option<SharedCallback<usize>>,
    key: Option<u64>,
    label: Option<String>,
    label_slots: OnceLock<Vec<RadioLabel>>,
}

impl Clone for RadioGroup {
    fn clone(&self) -> Self {
        Self {
            options: self.options.clone(),
            selected: self.selected,
            axis: self.axis,
            disabled: self.disabled,
            appearance: self.appearance.clone(),
            on_change: self.on_change.clone(),
            key: self.key,
            label: self.label.clone(),
            label_slots: OnceLock::new(),
        }
    }
}

impl RadioGroup {
    /// Creates a `RadioGroup` with `options` and the currently `selected` option index.
    #[must_use]
    pub fn new(options: impl Into<Vec<RadioOption>>, selected: Option<usize>) -> Self {
        Self {
            options: options.into(),
            selected,
            axis: Axis::Vertical,
            disabled: false,
            appearance: RadioGroupAppearance::Inherited,
            on_change: None,
            key: None,
            label: None,
            label_slots: OnceLock::new(),
        }
    }

    /// Sets the layout [`Axis`] (`Axis::Vertical` by default; supports `Axis::Horizontal`).
    #[must_use]
    pub const fn axis(mut self, axis: Axis) -> Self {
        self.axis = axis;
        self
    }

    /// Disables pointer and keyboard interaction for the entire group.
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        let _ = self.label_slots.take();
        self.disabled = disabled;
        self
    }

    /// Replaces the [`RadioGroupStyle`].
    #[must_use]
    pub fn style(mut self, style: RadioGroupStyle) -> Self {
        let _ = self.label_slots.take();
        self.appearance = RadioGroupAppearance::Explicit(Box::new(style));
        self
    }

    /// Applies a [`RadioGroupStyle`] derived from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(RadioGroupStyle::from_palette(palette))
    }

    /// Registers a callback invoked with the newly selected option index.
    #[must_use]
    pub fn on_change(mut self, handler: impl Fn(usize) + utils::MaybeSendSync + 'static) -> Self {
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
}

fn resolve_option_text_style(style: &RadioGroupStyle, disabled: bool) -> TextStyle {
    if disabled {
        style.text_style.clone().color(style.disabled_text_color)
    } else {
        style.text_style.clone()
    }
}

impl fmt::Debug for RadioGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RadioGroup")
            .field("option_count", &self.options.len())
            .field("selected", &self.selected)
            .field("axis", &self.axis)
            .field("disabled", &self.disabled)
            .field("appearance", &self.appearance)
            .field("has_on_change", &self.on_change.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl View for RadioGroup {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        let option_disabled: Vec<bool> = self.options.iter().map(|e| e.disabled).collect();
        let active_index = self
            .selected
            .filter(|&i| option_disabled.get(i).is_some_and(|&d| !d));
        RadioGroupWidget {
            axis: self.axis,
            selected: self.selected,
            option_disabled,
            disabled: self.disabled,
            appearance: self.appearance.clone(),
            on_change: self.on_change.clone(),
            item_layouts: Vec::new(),
            hovered_index: None,
            pressed_index: None,
            active_index,
            focus_presence: Presence::None,
            focus_reason: None,
            space_pressed: false,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        let slots = self.label_slots.get_or_init(|| {
            self.options
                .iter()
                .map(|opt| RadioLabel {
                    text: opt.label.clone(),
                    disabled: self.disabled || opt.disabled,
                    appearance: self.appearance.clone(),
                })
                .collect()
        });
        for slot in slots {
            children.child(slot);
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct RadioLabel {
    text: String,
    disabled: bool,
    appearance: RadioGroupAppearance,
}

impl View for RadioLabel {
    type ChildData = ();

    fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        let initial_version = ctx
            .context()
            .resource::<TextEngine>()
            .map(|engine| engine.version());
        RadioLabelWidget {
            text: self.text.clone(),
            disabled: self.disabled,
            appearance: self.appearance.clone(),
            font_version: Mutex::new(initial_version),
        }
    }
}

struct RadioLabelWidget {
    text: String,
    disabled: bool,
    appearance: RadioGroupAppearance,
    font_version: Mutex<Option<(u64, u64)>>,
}

impl RadioLabelWidget {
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

impl Widget for RadioLabelWidget {
    type V = RadioLabel;

    fn update(&mut self, view: &Self::V, ctx: &mut Context<'_>) -> Dirty {
        let font_changed = self.check_font_generation(ctx);
        let text_changed = self.text != view.text;
        let layout_style_changed =
            self.appearance.layout_style().text_style != view.appearance.layout_style().text_style;
        let visual_changed =
            self.appearance != view.appearance || self.disabled != view.disabled;
        self.text.clone_from(&view.text);
        self.disabled = view.disabled;
        self.appearance = view.appearance.clone();

        if font_changed || text_changed || layout_style_changed {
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
        constraints: Constraints,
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
        let style = self.appearance.layout_style();
        let content = TextContent::Plain(self.text.clone());
        let mut shaped = engine.shape_content(&content, &style.text_style, TextWrap::Wrap);
        let max_x = sanitize_limit(constraints.max_x());
        let hint_w = max_x.is_finite().then_some(max_x);
        shaped.break_lines(hint_w, TextAlign::Start, None);
        let [raw_w, raw_h] = shaped.size();
        let pref_w = sanitize_non_negative(raw_w);
        let pref_h = sanitize_non_negative(raw_h);
        let cw = shaped.content_widths();
        let min_x = sanitize_non_negative(cw.min).min(pref_w);
        let max_w = sanitize_non_negative(cw.max).max(pref_w);
        sanitize_measured(
            Bounds::xy(min_x, pref_h),
            Bounds::xy(pref_w, pref_h),
            Bounds::xy(max_w, pref_h),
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
        let style = self.appearance.resolve(ctx);
        let text_style = resolve_option_text_style(&style, self.disabled);
        let visual = TextVisual::new(self.text.clone()).style(text_style);
        let mut draw = Draw::default();
        visual.paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        draw
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ItemRect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

impl ItemRect {
    #[inline]
    #[must_use]
    fn contains(self, pos: [f32; 2]) -> bool {
        self.w > 0.0
            && self.h > 0.0
            && pos[0].is_finite()
            && pos[1].is_finite()
            && pos[0] >= self.x
            && pos[0] <= self.x + self.w
            && pos[1] >= self.y
            && pos[1] <= self.y + self.h
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct RadioItemLayout {
    hit_rect: ItemRect,
    indicator_origin: [f32; 2],
}

struct RadioGroupWidget {
    axis: Axis,
    selected: Option<usize>,
    option_disabled: Vec<bool>,
    disabled: bool,
    appearance: RadioGroupAppearance,
    on_change: Option<SharedCallback<usize>>,
    item_layouts: Vec<RadioItemLayout>,
    hovered_index: Option<usize>,
    pressed_index: Option<usize>,
    active_index: Option<usize>,
    focus_presence: Presence,
    focus_reason: Option<FocusReason>,
    space_pressed: bool,
}

impl RadioGroupWidget {
    #[inline]
    #[must_use]
    fn indicator_size(&self) -> f32 {
        sanitize_non_negative(self.appearance.layout_style().indicator_size)
    }

    #[inline]
    #[must_use]
    fn item_gap(&self) -> f32 {
        sanitize_non_negative(self.appearance.layout_style().item_gap)
    }

    #[inline]
    #[must_use]
    fn label_gap(&self) -> f32 {
        sanitize_non_negative(self.appearance.layout_style().label_gap)
    }

    #[inline]
    #[must_use]
    fn is_option_enabled(&self, index: usize) -> bool {
        !self.disabled && self.option_disabled.get(index).is_some_and(|&d| !d)
    }

    #[inline]
    #[must_use]
    fn has_enabled_option(&self) -> bool {
        !self.disabled && self.option_disabled.iter().any(|&d| !d)
    }

    #[must_use]
    fn first_enabled(&self) -> Option<usize> {
        if self.disabled {
            return None;
        }
        self.option_disabled.iter().position(|&d| !d)
    }

    #[must_use]
    fn last_enabled(&self) -> Option<usize> {
        if self.disabled {
            return None;
        }
        self.option_disabled.iter().rposition(|&d| !d)
    }

    #[must_use]
    fn next_enabled_wrapping(&self, from: Option<usize>) -> Option<usize> {
        let len = self.option_disabled.len();
        if self.disabled || len == 0 {
            return None;
        }
        let Some(start) = from.filter(|&i| i < len) else {
            return self.first_enabled();
        };
        for offset in 1..=len {
            let idx = (start + offset) % len;
            if self.is_option_enabled(idx) {
                return Some(idx);
            }
        }
        None
    }

    #[must_use]
    fn prev_enabled_wrapping(&self, from: Option<usize>) -> Option<usize> {
        let len = self.option_disabled.len();
        if self.disabled || len == 0 {
            return None;
        }
        let Some(start) = from.filter(|&i| i < len) else {
            return self.last_enabled();
        };
        for offset in 1..=len {
            let idx = (start + len - offset) % len;
            if self.is_option_enabled(idx) {
                return Some(idx);
            }
        }
        None
    }

    #[must_use]
    fn effective_active_index(&self) -> Option<usize> {
        self.active_index
            .filter(|&i| self.is_option_enabled(i))
            .or_else(|| self.selected.filter(|&i| self.is_option_enabled(i)))
            .or_else(|| self.first_enabled())
    }

    #[inline]
    #[must_use]
    fn focus_visible(&self) -> bool {
        self.has_enabled_option()
            && self.focus_presence.is_direct()
            && matches!(self.focus_reason, Some(FocusReason::Keyboard))
    }

    #[must_use]
    fn item_at_point(&self, pos: [f32; 2]) -> Option<usize> {
        self.item_layouts
            .iter()
            .position(|layout| layout.hit_rect.contains(pos))
    }

    #[must_use]
    fn enabled_item_at_point(&self, pos: [f32; 2]) -> Option<usize> {
        self.item_at_point(pos)
            .filter(|&i| self.is_option_enabled(i))
    }

    fn emit_change(&self, idx: usize) {
        if let Some(cb) = &self.on_change {
            cb(idx);
        }
    }

    fn handle_mouse(
        &mut self,
        event: &DeviceEvent,
        mouse_event: Option<MouseInput>,
    ) -> InputEffect {
        if self.disabled {
            return InputEffect::default();
        }
        if matches!(
            mouse_event,
            Some(MouseInput::Scroll { .. } | MouseInput::ScrollRaw { .. })
        ) {
            return InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Continue,
                capture: if self.pressed_index.is_some() {
                    PointerCapture::Shared
                } else {
                    PointerCapture::None
                },
            };
        }

        match mouse_event {
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(_),
                button: MouseLogicalButton::Primary,
            }) => {
                let Some(pos) = event.mouse_position() else {
                    return InputEffect::default();
                };
                let Some(idx) = self.enabled_item_at_point(pos) else {
                    return InputEffect::default();
                };
                let prev_hover = self.hovered_index;
                let prev_press = self.pressed_index;
                self.hovered_index = Some(idx);
                self.pressed_index = Some(idx);
                self.active_index = Some(idx);
                let dirty = if prev_hover != self.hovered_index || prev_press != self.pressed_index
                {
                    Dirty::RENDER
                } else {
                    Dirty::empty()
                };
                InputEffect {
                    dirty,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::Shared,
                }
            }
            Some(MouseInput::Click {
                click_state: ElementState::LongPressed(_),
                button: MouseLogicalButton::Primary,
            }) => {
                if self.pressed_index.is_none() {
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
                let Some(pressed) = self.pressed_index.take() else {
                    return InputEffect::default();
                };
                let hovered = event
                    .mouse_position()
                    .and_then(|pos| self.enabled_item_at_point(pos));
                self.hovered_index = hovered;
                if hovered == Some(pressed) && self.is_option_enabled(pressed) {
                    self.active_index = Some(pressed);
                    if self.selected != Some(pressed) {
                        self.emit_change(pressed);
                    }
                }
                InputEffect {
                    dirty: Dirty::RENDER,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            None | Some(MouseInput::Moved { .. }) => {
                let next_hover = event
                    .mouse_position()
                    .and_then(|pos| self.enabled_item_at_point(pos));
                let dirty = if self.hovered_index != next_hover {
                    self.hovered_index = next_hover;
                    Dirty::RENDER
                } else {
                    Dirty::empty()
                };
                InputEffect {
                    dirty,
                    propagation: Propagation::Continue,
                    capture: if self.pressed_index.is_some() {
                        PointerCapture::Shared
                    } else {
                        PointerCapture::None
                    },
                }
            }
            _ if self.pressed_index.is_some() => InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Continue,
                capture: PointerCapture::Shared,
            },
            _ => InputEffect::default(),
        }
    }

    fn handle_keyboard(&mut self, key: &KeyInput) -> InputEffect {
        if !self.has_enabled_option() || !self.focus_presence.is_direct() {
            return InputEffect::default();
        }
        if key.ctrl_held() || key.alt_held() || key.super_held() {
            return InputEffect::default();
        }

        match key.logical_key() {
            Key::Named(NamedKey::ArrowUp | NamedKey::ArrowLeft)
                if matches!(key.state(), ElementState::Pressed(_)) =>
            {
                let prev = self.effective_active_index();
                if let Some(target) = self.prev_enabled_wrapping(prev) {
                    return self.navigate_to(target, prev);
                }
                InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            Key::Named(NamedKey::ArrowDown | NamedKey::ArrowRight)
                if matches!(key.state(), ElementState::Pressed(_)) =>
            {
                let prev = self.effective_active_index();
                if let Some(target) = self.next_enabled_wrapping(prev) {
                    return self.navigate_to(target, prev);
                }
                InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            Key::Named(NamedKey::Home) if matches!(key.state(), ElementState::Pressed(_)) => {
                let prev = self.effective_active_index();
                if let Some(target) = self.first_enabled() {
                    return self.navigate_to(target, prev);
                }
                InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            Key::Named(NamedKey::End) if matches!(key.state(), ElementState::Pressed(_)) => {
                let prev = self.effective_active_index();
                if let Some(target) = self.last_enabled() {
                    return self.navigate_to(target, prev);
                }
                InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            Key::Named(NamedKey::Enter) if matches!(key.state(), ElementState::Pressed(_)) => {
                if !key.is_repeat()
                    && let Some(target) = self.effective_active_index()
                {
                    let prev_active = self.active_index;
                    self.active_index = Some(target);
                    if self.selected != Some(target) {
                        self.emit_change(target);
                    }
                    let dirty = if prev_active != self.active_index {
                        Dirty::RENDER
                    } else {
                        Dirty::empty()
                    };
                    return InputEffect {
                        dirty,
                        propagation: Propagation::Stop,
                        capture: PointerCapture::None,
                    };
                }
                InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            Key::Character(text) if text == " " => match key.state() {
                ElementState::Pressed(_) => {
                    if !key.is_repeat() {
                        self.space_pressed = true;
                        return InputEffect {
                            dirty: Dirty::RENDER,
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
                    InputEffect::default()
                }
                ElementState::Released(_) if self.space_pressed => {
                    self.space_pressed = false;
                    if let Some(target) = self.effective_active_index() {
                        self.active_index = Some(target);
                        if self.selected != Some(target) {
                            self.emit_change(target);
                        }
                    }
                    InputEffect {
                        dirty: Dirty::RENDER,
                        propagation: Propagation::Stop,
                        capture: PointerCapture::None,
                    }
                }
                _ => InputEffect::default(),
            },
            _ => InputEffect::default(),
        }
    }

    fn navigate_to(&mut self, target: usize, prev_active: Option<usize>) -> InputEffect {
        let active_changed = self.active_index != Some(target);
        self.active_index = Some(target);
        if self.selected != Some(target) || prev_active != Some(target) {
            self.emit_change(target);
        }
        InputEffect {
            dirty: if active_changed {
                Dirty::RENDER
            } else {
                Dirty::empty()
            },
            propagation: Propagation::Stop,
            capture: PointerCapture::None,
        }
    }
}

impl Widget for RadioGroupWidget {
    type V = RadioGroup;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let next_disabled: Vec<bool> = view.options.iter().map(|e| e.disabled).collect();
        let prev_layout = self.appearance.layout_style();
        let next_layout = view.appearance.layout_style();
        let layout_changed = self.axis != view.axis
            || self.option_disabled.len() != next_disabled.len()
            || sanitize_non_negative(prev_layout.indicator_size)
                != sanitize_non_negative(next_layout.indicator_size)
            || sanitize_non_negative(prev_layout.item_gap)
                != sanitize_non_negative(next_layout.item_gap)
            || sanitize_non_negative(prev_layout.label_gap)
                != sanitize_non_negative(next_layout.label_gap);

        let selected_changed = self.selected != view.selected;
        let render_changed = selected_changed
            || self.disabled != view.disabled
            || self.option_disabled != next_disabled
            || self.appearance != view.appearance;

        self.axis = view.axis;
        self.selected = view.selected;
        self.option_disabled = next_disabled;
        self.disabled = view.disabled;
        self.appearance = view.appearance.clone();
        self.on_change = view.on_change.clone();

        if selected_changed {
            self.active_index = self.selected.filter(|&i| self.is_option_enabled(i));
        } else if self
            .active_index
            .is_some_and(|i| !self.is_option_enabled(i))
        {
            self.active_index = None;
        }

        if self.disabled {
            self.hovered_index = None;
            self.pressed_index = None;
            self.space_pressed = false;
        } else {
            if self
                .hovered_index
                .is_some_and(|i| !self.is_option_enabled(i))
            {
                self.hovered_index = None;
            }
            if self
                .pressed_index
                .is_some_and(|i| !self.is_option_enabled(i))
            {
                self.pressed_index = None;
            }
        }

        let mut dirty = Dirty::empty();
        if layout_changed {
            dirty |= Dirty::LAYOUT | Dirty::RENDER;
        } else if render_changed {
            dirty |= Dirty::RENDER;
        }
        dirty
    }

    fn input(
        &mut self,
        _bounds: Bounds,
        event: &DeviceEvent,
        _ctx: &mut Context<'_>,
    ) -> InputEffect {
        match event.event() {
            DeviceEventData::MouseInput {
                event: mouse_event, ..
            } => self.handle_mouse(event, *mouse_event),
            DeviceEventData::Keyboard(key) => self.handle_keyboard(key),
            _ => InputEffect::default(),
        }
    }

    fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
        match event {
            WidgetEvent::HoverChanged(presence) => {
                if !presence.is_within() && self.hovered_index.take().is_some() {
                    return Dirty::RENDER;
                }
                Dirty::empty()
            }
            WidgetEvent::FocusChanged { presence, reason } => {
                let prev_ring = self.focus_visible();
                self.focus_presence = presence;
                self.focus_reason = if presence.is_within() {
                    Some(reason)
                } else {
                    None
                };
                if !presence.is_direct() {
                    self.space_pressed = false;
                }
                if self.focus_visible() != prev_ring {
                    Dirty::RENDER
                } else {
                    Dirty::empty()
                }
            }
            WidgetEvent::CaptureLost => {
                if self.pressed_index.take().is_some() {
                    Dirty::RENDER
                } else {
                    Dirty::empty()
                }
            }
            WidgetEvent::ActiveChanged(_) => Dirty::empty(),
        }
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::OPAQUE
    }

    fn focus_policy(&self) -> FocusPolicy {
        if self.has_enabled_option() {
            FocusPolicy::TabStop
        } else {
            FocusPolicy::None
        }
    }

    fn cursor(&self, _bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> Option<CursorIcon> {
        if self.disabled {
            return None;
        }
        let pos = ray.intersect_xy()?;
        self.enabled_item_at_point(pos)
            .map(|_| CursorIcon::Pointer)
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> bool {
        has_positive_xy(bounds)
            && bounds.z >= 0.0
            && ray.intersect_xy().is_some_and(|[x, y]| {
                (0.0..=bounds.x).contains(&x) && (0.0..=bounds.y).contains(&y)
            })
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        if children.is_empty() {
            return Measured::exact(Bounds::xy(0.0, 0.0));
        }

        let indicator = self.indicator_size();
        let prefix = indicator + self.label_gap();
        let gap = self.item_gap();
        let [cx_min, cx_max] = sanitize_range(constraints.x);

        match self.axis {
            Axis::Vertical => {
                let child_x_min = (cx_min - prefix).max(0.0);
                let child_x_max = if cx_max.is_finite() {
                    (cx_max - prefix).max(0.0)
                } else {
                    Constraints::UNBOUNDED
                };
                let child_constraints = Constraints::new(
                    [child_x_min.min(child_x_max), child_x_max],
                    [0.0, Constraints::UNBOUNDED],
                    constraints.z,
                );

                let mut count = 0usize;
                let mut min_w = 0.0_f32;
                let mut pref_w = 0.0_f32;
                let mut max_w = 0.0_f32;
                let mut total_min_h = 0.0_f32;
                let mut total_pref_h = 0.0_f32;

                children.for_each(|_, mut child| {
                    let tm = child.measure(child_constraints, ctx);
                    count += 1;
                    min_w = min_w.max(prefix + tm.min.x);
                    pref_w = pref_w.max(prefix + tm.preferred.x);
                    max_w = if max_w.is_finite() && tm.max.x.is_finite() {
                        max_w.max(prefix + tm.max.x)
                    } else {
                        Constraints::UNBOUNDED
                    };
                    total_min_h += indicator.max(tm.min.y);
                    total_pref_h += indicator.max(tm.preferred.y);
                });

                let gaps = gap * count.saturating_sub(1) as f32;
                sanitize_measured(
                    Bounds::xy(min_w, total_min_h + gaps),
                    Bounds::xy(pref_w, total_pref_h + gaps),
                    Bounds::xy(max_w, total_pref_h + gaps),
                )
            }
            Axis::Horizontal => {
                let child_constraints = Constraints::new(
                    [0.0, Constraints::UNBOUNDED],
                    [0.0, sanitize_limit(constraints.y[1])],
                    constraints.z,
                );

                let mut count = 0usize;
                let mut total_min_w = 0.0_f32;
                let mut total_pref_w = 0.0_f32;
                let mut total_max_w = 0.0_f32;
                let mut min_h = indicator;
                let mut pref_h = indicator;

                children.for_each(|_, mut child| {
                    let tm = child.measure(child_constraints, ctx);
                    count += 1;
                    total_min_w += prefix + tm.min.x;
                    total_pref_w += prefix + tm.preferred.x;
                    total_max_w = if total_max_w.is_finite() && tm.max.x.is_finite() {
                        total_max_w + prefix + tm.max.x
                    } else {
                        Constraints::UNBOUNDED
                    };
                    min_h = min_h.max(tm.min.y);
                    pref_h = pref_h.max(tm.preferred.y);
                });

                let gaps = gap * count.saturating_sub(1) as f32;
                let max_x = if total_max_w.is_finite() {
                    total_max_w + gaps
                } else {
                    Constraints::UNBOUNDED
                };
                sanitize_measured(
                    Bounds::xy(total_min_w + gaps, min_h),
                    Bounds::xy(total_pref_w + gaps, pref_h),
                    Bounds::xy(max_x, pref_h),
                )
            }
        }
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let indicator = self.indicator_size();
        let prefix = indicator + self.label_gap();
        let gap = self.item_gap();
        let mut next_layouts = Vec::with_capacity(children.len());

        match self.axis {
            Axis::Vertical => {
                let avail_w = bounds.x.max(0.0);
                let text_avail_w = (avail_w - prefix).max(0.0);
                let child_constraints = Constraints::new(
                    [0.0, text_avail_w],
                    [0.0, Constraints::UNBOUNDED],
                    [0.0, bounds.z.max(0.0)],
                );
                let mut cursor_y = 0.0_f32;
                let mut idx = 0usize;

                children.for_each(|_, mut child| {
                    if idx > 0 {
                        cursor_y += gap;
                    }
                    let tm = child.measure(child_constraints, ctx);
                    let tw = resolve_axis_fit(text_avail_w, tm.min.x, tm.max.x);
                    let th = tm.preferred.y.max(0.0);
                    let row_h = indicator.max(th);
                    let text_y = cursor_y + ((row_h - th) * 0.5).max(0.0);
                    let indicator_y = cursor_y + ((row_h - indicator) * 0.5).max(0.0);

                    child.layout(
                        Position {
                            bounds: Bounds::new(tw, th, tm.preferred.z),
                            affine: Matrix4::new_translation(&Vector3::new(prefix, text_y, 0.0)),
                        },
                        ctx,
                    );

                    next_layouts.push(RadioItemLayout {
                        hit_rect: ItemRect {
                            x: 0.0,
                            y: cursor_y,
                            w: avail_w,
                            h: row_h,
                        },
                        indicator_origin: [0.0, indicator_y],
                    });
                    cursor_y += row_h;
                    idx += 1;
                });
            }
            Axis::Horizontal => {
                let avail_h = bounds.y.max(0.0);
                let child_constraints = Constraints::new(
                    [0.0, Constraints::UNBOUNDED],
                    [0.0, avail_h],
                    [0.0, bounds.z.max(0.0)],
                );
                let mut cursor_x = 0.0_f32;
                let mut idx = 0usize;

                children.for_each(|_, mut child| {
                    if idx > 0 {
                        cursor_x += gap;
                    }
                    let tm = child.measure(child_constraints, ctx);
                    let tw = tm.preferred.x.max(0.0);
                    let th = resolve_axis_fit(avail_h, tm.min.y, tm.max.y);
                    let item_w = prefix + tw;
                    let row_h = avail_h.max(indicator.max(th));
                    let text_y = ((row_h - th) * 0.5).max(0.0);
                    let indicator_y = ((row_h - indicator) * 0.5).max(0.0);

                    child.layout(
                        Position {
                            bounds: Bounds::new(tw, th, tm.preferred.z),
                            affine: Matrix4::new_translation(&Vector3::new(
                                cursor_x + prefix,
                                text_y,
                                0.0,
                            )),
                        },
                        ctx,
                    );

                    next_layouts.push(RadioItemLayout {
                        hit_rect: ItemRect {
                            x: cursor_x,
                            y: 0.0,
                            w: item_w,
                            h: row_h,
                        },
                        indicator_origin: [cursor_x, indicator_y],
                    });
                    cursor_x += item_w;
                    idx += 1;
                });
            }
        }

        if self.item_layouts != next_layouts {
            self.item_layouts = next_layouts;
            LayoutEffect::RenderChanged
        } else {
            LayoutEffect::Unchanged
        }
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        let style = self.appearance.resolve(ctx);
        let indicator = sanitize_non_negative(style.indicator_size);
        if !has_positive_xy(bounds) || indicator <= 0.0 || self.item_layouts.is_empty() {
            return draw;
        }

        let dot = sanitize_non_negative(style.dot_size).min(indicator);
        let focus_visible = self.focus_visible();
        let active = self.effective_active_index();

        for (i, item) in self.item_layouts.iter().enumerate() {
            let is_disabled = !self.is_option_enabled(i);
            let is_selected = self.selected == Some(i);
            let is_hovered = !is_disabled && self.hovered_index == Some(i);
            let is_pressed = !is_disabled
                && (self.pressed_index == Some(i) || (self.space_pressed && active == Some(i)));
            let is_focused_item = focus_visible && active == Some(i);

            if is_focused_item && item.hit_rect.w > 0.0 && item.hit_rect.h > 0.0 {
                let ring_shape = ShapeStyle::rounded(FOCUS_RING_RADIUS)
                    .stroke(FOCUS_RING_WIDTH, style.focus_ring_color);
                paint_visual_at(
                    &ring_shape,
                    Bounds::xy(
                        item.hit_rect.w + 2.0 * FOCUS_RING_OUTSET,
                        item.hit_rect.h + 2.0 * FOCUS_RING_OUTSET,
                    ),
                    [
                        item.hit_rect.x - FOCUS_RING_OUTSET,
                        item.hit_rect.y - FOCUS_RING_OUTSET,
                    ],
                    ctx,
                    &mut draw,
                );
            }

            let fill = if is_disabled {
                style.disabled_bg
            } else if is_hovered || is_pressed {
                style.hover_bg
            } else {
                style.bg
            };

            let (border_w, border_color) = if is_disabled {
                (1.5, style.disabled_border)
            } else if is_selected {
                (2.0, style.selected_border)
            } else if is_hovered || is_pressed {
                (1.5, style.selected_border)
            } else {
                (1.5, style.border)
            };

            let circle = ShapeStyle::circle()
                .fill(fill)
                .stroke(border_w, border_color);
            paint_visual_at(
                &circle,
                Bounds::xy(indicator, indicator),
                item.indicator_origin,
                ctx,
                &mut draw,
            );

            if is_selected && dot > 0.0 {
                let dot_color = if is_disabled {
                    style.disabled_dot
                } else {
                    style.dot_color
                };
                if !dot_color.is_transparent() {
                    let offset = (indicator - dot) * 0.5;
                    let dot_shape = ShapeStyle::circle().fill(dot_color);
                    paint_visual_at(
                        &dot_shape,
                        Bounds::xy(dot, dot),
                        [
                            item.indicator_origin[0] + offset,
                            item.indicator_origin[1] + offset,
                        ],
                        ctx,
                        &mut draw,
                    );
                }
            }
        }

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

    use crate::function::KeyArea;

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

    fn move_mouse(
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
            .expect("move");
        let _ = input::input(tree, &ev, env, services);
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
    fn radio_group_click_and_hover_select_enabled_options_and_skip_disabled() {
        let emitted = Arc::new(Mutex::new(Vec::new()));
        let emitted_c = Arc::clone(&emitted);

        let group = RadioGroup::new(
            vec![
                RadioOption::new("Small"),
                RadioOption::new("Medium").disabled(true),
                RadioOption::new("Large"),
            ],
            Some(0),
        )
        .key(11)
        .label("size-radio")
        .on_change(move |idx| emitted_c.lock().expect("lock").push(idx));

        assert_eq!(View::key(&group), Some(11));
        assert_eq!(View::label(&group), Some("size-radio"));
        assert!(format!("{group:?}").contains("RadioGroup"));

        let (mut tree, mut services, env) = setup_tree(&group, Bounds::xy(200.0, 120.0));
        let mut device = DeviceEventState::default();

        // Hover over option 0 -> Pointer cursor.
        move_mouse(&mut device, &mut tree, [20.0, 9.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Pointer);

        // Hover over disabled option 1 (around y = 28..46) -> Default cursor.
        move_mouse(&mut device, &mut tree, [20.0, 36.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Default);

        // Clicking disabled option 1 emits nothing.
        click_at(&mut device, &mut tree, [20.0, 36.0], env, &mut services);
        assert!(emitted.lock().expect("lock").is_empty());

        // Clicking enabled option 2 (around y = 56..74) emits 2.
        click_at(&mut device, &mut tree, [20.0, 64.0], env, &mut services);
        assert_eq!(*emitted.lock().expect("lock"), vec![2]);
    }

    #[test]
    fn radio_group_keyboard_nav_wraps_skips_disabled_and_passes_modifiers() {
        let emitted = Arc::new(Mutex::new(Vec::new()));
        let bubbled = Arc::new(Mutex::new(Vec::new()));

        let make = |selected: Option<usize>| {
            let emitted_c = Arc::clone(&emitted);
            let bubbled_c = Arc::clone(&bubbled);
            KeyArea::new(
                RadioGroup::new(
                    vec![
                        RadioOption::new("Alpha"),
                        RadioOption::new("Beta").disabled(true),
                        RadioOption::new("Gamma"),
                        RadioOption::new("Delta"),
                    ],
                    selected,
                )
                .on_change(move |idx| emitted_c.lock().expect("lock").push(idx)),
            )
            .on_key_down(move |key| {
                bubbled_c
                    .lock()
                    .expect("lock")
                    .push((key.logical_key().clone(), key.modifiers()));
                Propagation::Continue
            })
        };

        let (mut tree, mut services, env) = setup_tree(&make(Some(0)), Bounds::xy(200.0, 140.0));

        // Tab focuses the RadioGroup as a single TabStop.
        let tab = key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &tab, env, &mut services);

        // ArrowDown from 0 skips disabled 1 -> selects 2.
        let down = key_event(
            Key::Named(NamedKey::ArrowDown),
            ElementState::Pressed(1),
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &down, env, &mut services);
        assert_eq!(*emitted.lock().expect("lock"), vec![2]);

        tree.update(&make(Some(2)), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);

        // End -> 3; then ArrowRight wraps to 0; then ArrowUp wraps back to 3; Home -> 0.
        for (key, expected) in [
            (NamedKey::End, 3),
            (NamedKey::ArrowRight, 0),
            (NamedKey::ArrowUp, 3),
            (NamedKey::Home, 0),
        ] {
            let ev = key_event(Key::Named(key), ElementState::Pressed(1), Modifiers::empty());
            let _ = input::input(&mut tree, &ev, env, &mut services);
            tree.update(&make(Some(expected)), env, &mut services);
            let _ = poll::poll(&mut tree, env, &mut services);
        }
        assert_eq!(*emitted.lock().expect("lock"), vec![2, 3, 0, 3, 0]);

        // Modifier shortcuts (Alt+Home, Ctrl+ArrowDown) MUST pass through to parent KeyArea!
        bubbled.lock().expect("lock").clear();
        let alt_home = key_event(
            Key::Named(NamedKey::Home),
            ElementState::Pressed(1),
            Modifiers::ALT,
        );
        let _ = input::input(&mut tree, &alt_home, env, &mut services);
        let ctrl_down = key_event(
            Key::Named(NamedKey::ArrowDown),
            ElementState::Pressed(1),
            Modifiers::CONTROL,
        );
        let _ = input::input(&mut tree, &ctrl_down, env, &mut services);

        assert_eq!(emitted.lock().expect("lock").len(), 5);
        assert_eq!(bubbled.lock().expect("lock").len(), 2);
    }

    #[test]
    fn radio_group_horizontal_layout_rendering_and_palette_work() {
        let dark = RadioGroupStyle::from_palette(&ControlPalette::dark());
        let light = RadioGroupStyle::from_palette(&ControlPalette::light());
        assert_eq!(RadioGroupStyle::default(), dark);
        assert_ne!(dark.bg, light.bg);

        let group = RadioGroup::new(
            vec![RadioOption::new("One"), RadioOption::new("Two")],
            Some(1),
        )
        .axis(Axis::Horizontal)
        .palette(&ControlPalette::light());

        let (mut tree, mut services, env) = setup_tree(&group, Bounds::xy(240.0, 40.0));
        let scene = render::render(&mut tree, env, &mut services).expect("render");
        // Two radio circles (fill+border each) + 1 inner dot + 2 text labels > 0 objects.
        assert!(scene.phases[0].objects.len() >= 5);

        // Disabled group ignores clicks and produces valid render.
        let emitted = Arc::new(Mutex::new(Vec::new()));
        let emitted_c = Arc::clone(&emitted);
        let disabled = RadioGroup::new(vec![RadioOption::new("A"), RadioOption::new("B")], None)
            .disabled(true)
            .on_change(move |i| emitted_c.lock().expect("lock").push(i));
        tree.update(&disabled, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 80.0), env, &mut services);
        let mut device = DeviceEventState::default();
        click_at(&mut device, &mut tree, [12.0, 10.0], env, &mut services);
        assert!(emitted.lock().expect("lock").is_empty());
    }

    #[test]
    fn radio_group_inherits_provided_control_palette_and_respects_explicit_override() {
        use std::path::Path;

        use matcha_better_tree::provide::Provide;

        use crate::model::{GenericFamily, TextEngine};

        let setup_with_font = |view: &Provide<ControlPalette, RadioGroup>| {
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
            layout::layout(&mut tree, Bounds::xy(200.0, 80.0), env, &mut services);
            (tree, services, env)
        };

        let dark = ControlPalette::dark();
        let light = ControlPalette::light();

        let make_inherited = || {
            RadioGroup::new(
                vec![RadioOption::new("Small"), RadioOption::new("Large")],
                Some(0),
            )
        };
        let (mut tree, mut services, env) = setup_with_font(&Provide::new(dark, make_inherited()));
        let dark_textures: Vec<_> = render::render(&mut tree, env, &mut services)
            .expect("dark")
            .phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        // 2 circles (fill+border) + 1 dot + 2 text labels = 7 objects.
        assert_eq!(dark_textures.len(), 7);

        tree.update(&Provide::new(light, make_inherited()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let light_textures: Vec<_> = render::render(&mut tree, env, &mut services)
            .expect("light")
            .phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        assert_eq!(light_textures.len(), 7);
        assert_ne!(light_textures[0], dark_textures[0], "indicator fill must update");
        assert_ne!(light_textures[5], dark_textures[5], "first option label must update");
        assert_ne!(light_textures[6], dark_textures[6], "second option label must update");

        let make_explicit = || {
            RadioGroup::new(
                vec![RadioOption::new("Small"), RadioOption::new("Large")],
                Some(0),
            )
            .palette(&dark)
        };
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
