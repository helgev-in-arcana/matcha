//! Segmented pill selection control ([`SegmentedControl`], [`SegmentOption`], and
//! [`SegmentedControlStyle`]).
//!
//! `SegmentedControl` arranges equal-width mutually exclusive segments inside a single
//! rounded track pill with an elevated/accent active segment pill, per-segment hover tint,
//! and Active Descendant keyboard navigation (`ArrowLeft`, `ArrowRight`, `Home`, `End`,
//! `Space`, `Enter`) skipping disabled segments. Its retained `Widget` stays private behind
//! [`View::build`].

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
use crate::metrics::{EdgeInsets, sanitize_bounds, sanitize_measured, sanitize_non_negative};
use crate::model::resources::has_positive_xy;
use crate::model::text::TextContent;
use crate::model::{
    Color, CornerRadius, FontWeight, PaintSink, ShapeStyle, TextAlign, TextEngine, TextStyle,
    TextVisual, TextWrap, Visual,
};

use super::style::{
    ControlPalette, FOCUS_RING_WIDTH, control_text_style, paint_visual_at, resolve_axis_fit,
};

/// Single segment option inside a [`SegmentedControl`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentOption {
    /// Visible label centered inside this segment.
    pub label: String,
    /// Disables pointer and keyboard selection for this individual segment.
    pub disabled: bool,
}

impl SegmentOption {
    /// Creates an enabled [`SegmentOption`] with `label`.
    #[must_use]
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            disabled: false,
        }
    }

    /// Sets whether this segment is individually disabled.
    #[must_use]
    pub const fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }
}

/// Complete visual and spacing styling descriptor for [`SegmentedControl`].
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentedControlStyle {
    /// Outer track pill fill color.
    pub track_bg: Color,
    /// Outer track pill hairline border color.
    pub track_border: Color,
    /// Hover tint fill color for non-active enabled segments.
    pub segment_hover_bg: Color,
    /// Elevated/accent fill color for the active selected segment.
    pub active_bg: Color,
    /// Border color for the active selected segment pill.
    pub active_border: Color,
    /// Base typography for inactive enabled segments.
    pub text_style: TextStyle,
    /// Foreground color for the active selected segment label.
    pub active_text_color: Color,
    /// Foreground color for disabled segment labels.
    pub disabled_text_color: Color,
    /// Keyboard focus-visible outline ring color.
    pub focus_ring_color: Color,
    /// Outer track pill corner radii (default `8.0` uniform).
    pub radius: CornerRadius,
    /// Individual segment pill corner radii (default `6.0` uniform).
    pub segment_radius: CornerRadius,
    /// Uniform inset between outer track border and inner segments (default `3.0`).
    pub padding: f32,
    /// Inner padding inside each segment around its label (default `12.0` horizontal, `6.0` vertical).
    pub segment_padding: EdgeInsets,
}

impl SegmentedControlStyle {
    /// Derives a [`SegmentedControlStyle`] from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            track_bg: palette.well,
            track_border: palette.border,
            segment_hover_bg: palette.surface_hover,
            active_bg: palette.accent,
            active_border: palette.accent_hover,
            text_style: control_text_style(palette.text).font_weight(FontWeight::MEDIUM),
            active_text_color: palette.text_on_accent,
            disabled_text_color: palette.disabled_fg,
            focus_ring_color: palette.focus_ring,
            radius: CornerRadius::all(8.0),
            segment_radius: CornerRadius::all(6.0),
            padding: 3.0,
            segment_padding: EdgeInsets::symmetric(12.0, 6.0),
        }
    }
}

impl Default for SegmentedControlStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::dark())
    }
}

#[derive(Debug, Clone, PartialEq)]
enum SegmentedControlAppearance {
    Inherited,
    Explicit(Box<SegmentedControlStyle>),
}

impl SegmentedControlAppearance {
    #[must_use]
    fn layout_style(&self) -> Cow<'_, SegmentedControlStyle> {
        match self {
            Self::Inherited => Cow::Owned(SegmentedControlStyle::default()),
            Self::Explicit(style) => Cow::Borrowed(style.as_ref()),
        }
    }

    #[must_use]
    fn resolve(&self, ctx: &mut Context<'_>) -> Cow<'_, SegmentedControlStyle> {
        match self {
            Self::Inherited => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                Cow::Owned(SegmentedControlStyle::from_palette(&palette))
            }
            Self::Explicit(style) => Cow::Borrowed(style.as_ref()),
        }
    }
}

/// Controlled horizontal segmented selection control.
///
/// Renders equal-width segments inside a rounded track pill. The caller owns the
/// authoritative `selected` index; clicking an enabled segment or navigating with
/// `ArrowLeft`, `ArrowRight`, `Home`, or `End` emits the newly chosen index via
/// [`Self::on_change`].
pub struct SegmentedControl {
    options: Vec<SegmentOption>,
    selected: usize,
    disabled: bool,
    appearance: SegmentedControlAppearance,
    on_change: Option<SharedCallback<usize>>,
    key: Option<u64>,
    label: Option<String>,
    label_slots: OnceLock<Vec<SegmentLabel>>,
}

impl Clone for SegmentedControl {
    fn clone(&self) -> Self {
        Self {
            options: self.options.clone(),
            selected: self.selected,
            disabled: self.disabled,
            appearance: self.appearance.clone(),
            on_change: self.on_change.clone(),
            key: self.key,
            label: self.label.clone(),
            label_slots: OnceLock::new(),
        }
    }
}

impl SegmentedControl {
    /// Creates a `SegmentedControl` with `options` and the currently `selected` index.
    #[must_use]
    pub fn new(options: impl Into<Vec<SegmentOption>>, selected: usize) -> Self {
        Self {
            options: options.into(),
            selected,
            disabled: false,
            appearance: SegmentedControlAppearance::Inherited,
            on_change: None,
            key: None,
            label: None,
            label_slots: OnceLock::new(),
        }
    }

    /// Disables pointer and keyboard interaction for the entire control.
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        let _ = self.label_slots.take();
        self.disabled = disabled;
        self
    }

    /// Replaces the [`SegmentedControlStyle`].
    #[must_use]
    pub fn style(mut self, style: SegmentedControlStyle) -> Self {
        let _ = self.label_slots.take();
        self.appearance = SegmentedControlAppearance::Explicit(Box::new(style));
        self
    }

    /// Applies a [`SegmentedControlStyle`] derived from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(SegmentedControlStyle::from_palette(palette))
    }

    /// Registers a callback invoked with the newly selected segment index.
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

fn resolve_segment_text_style(
    style: &SegmentedControlStyle,
    disabled: bool,
    active: bool,
) -> TextStyle {
    if disabled {
        style.text_style.clone().color(style.disabled_text_color)
    } else if active {
        style.text_style.clone().color(style.active_text_color)
    } else {
        style.text_style.clone()
    }
}

impl fmt::Debug for SegmentedControl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SegmentedControl")
            .field("segment_count", &self.options.len())
            .field("selected", &self.selected)
            .field("disabled", &self.disabled)
            .field("appearance", &self.appearance)
            .field("has_on_change", &self.on_change.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl View for SegmentedControl {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        let segment_disabled: Vec<bool> = self.options.iter().map(|e| e.disabled).collect();
        let active_index = segment_disabled
            .get(self.selected)
            .is_some_and(|&d| !d)
            .then_some(self.selected);
        SegmentedControlWidget {
            selected: self.selected,
            segment_disabled,
            disabled: self.disabled,
            appearance: self.appearance.clone(),
            on_change: self.on_change.clone(),
            segment_rects: Vec::new(),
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
                .enumerate()
                .map(|(idx, opt)| SegmentLabel {
                    text: opt.label.clone(),
                    disabled: self.disabled || opt.disabled,
                    active: idx == self.selected,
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
struct SegmentLabel {
    text: String,
    disabled: bool,
    active: bool,
    appearance: SegmentedControlAppearance,
}

impl View for SegmentLabel {
    type ChildData = ();

    fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        let initial_version = ctx
            .context()
            .resource::<TextEngine>()
            .map(|engine| engine.version());
        SegmentLabelWidget {
            text: self.text.clone(),
            disabled: self.disabled,
            active: self.active,
            appearance: self.appearance.clone(),
            font_version: Mutex::new(initial_version),
        }
    }
}

struct SegmentLabelWidget {
    text: String,
    disabled: bool,
    active: bool,
    appearance: SegmentedControlAppearance,
    font_version: Mutex<Option<(u64, u64)>>,
}

impl SegmentLabelWidget {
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

impl Widget for SegmentLabelWidget {
    type V = SegmentLabel;

    fn update(&mut self, view: &Self::V, ctx: &mut Context<'_>) -> Dirty {
        let font_changed = self.check_font_generation(ctx);
        let text_changed = self.text != view.text;
        let layout_style_changed =
            self.appearance.layout_style().text_style != view.appearance.layout_style().text_style;
        let visual_changed = self.appearance != view.appearance
            || self.disabled != view.disabled
            || self.active != view.active;
        self.text.clone_from(&view.text);
        self.disabled = view.disabled;
        self.active = view.active;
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
        let style = self.appearance.layout_style();
        let content = TextContent::Plain(self.text.clone());
        let mut shaped = engine.shape_content(&content, &style.text_style, TextWrap::NoWrap);
        shaped.break_lines(None, TextAlign::Center, None);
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
        let text_style = resolve_segment_text_style(&style, self.disabled, self.active);
        let visual = TextVisual::new(self.text.clone())
            .style(text_style)
            .align(TextAlign::Center)
            .wrap(TextWrap::NoWrap);
        let mut draw = Draw::default();
        visual.paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        draw
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct SegmentRect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

impl SegmentRect {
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

struct SegmentedControlWidget {
    selected: usize,
    segment_disabled: Vec<bool>,
    disabled: bool,
    appearance: SegmentedControlAppearance,
    on_change: Option<SharedCallback<usize>>,
    segment_rects: Vec<SegmentRect>,
    hovered_index: Option<usize>,
    pressed_index: Option<usize>,
    active_index: Option<usize>,
    focus_presence: Presence,
    focus_reason: Option<FocusReason>,
    space_pressed: bool,
}

impl SegmentedControlWidget {
    #[inline]
    #[must_use]
    fn track_padding(&self) -> f32 {
        sanitize_non_negative(self.appearance.layout_style().padding)
    }

    #[inline]
    #[must_use]
    fn is_segment_enabled(&self, index: usize) -> bool {
        !self.disabled && self.segment_disabled.get(index).is_some_and(|&d| !d)
    }

    #[inline]
    #[must_use]
    fn has_enabled_segment(&self) -> bool {
        !self.disabled && self.segment_disabled.iter().any(|&d| !d)
    }

    #[must_use]
    fn first_enabled(&self) -> Option<usize> {
        if self.disabled {
            return None;
        }
        self.segment_disabled.iter().position(|&d| !d)
    }

    #[must_use]
    fn last_enabled(&self) -> Option<usize> {
        if self.disabled {
            return None;
        }
        self.segment_disabled.iter().rposition(|&d| !d)
    }

    #[must_use]
    fn next_enabled_wrapping(&self, from: Option<usize>) -> Option<usize> {
        let len = self.segment_disabled.len();
        if self.disabled || len == 0 {
            return None;
        }
        let Some(start) = from.filter(|&i| i < len) else {
            return self.first_enabled();
        };
        for offset in 1..=len {
            let idx = (start + offset) % len;
            if self.is_segment_enabled(idx) {
                return Some(idx);
            }
        }
        None
    }

    #[must_use]
    fn prev_enabled_wrapping(&self, from: Option<usize>) -> Option<usize> {
        let len = self.segment_disabled.len();
        if self.disabled || len == 0 {
            return None;
        }
        let Some(start) = from.filter(|&i| i < len) else {
            return self.last_enabled();
        };
        for offset in 1..=len {
            let idx = (start + len - offset) % len;
            if self.is_segment_enabled(idx) {
                return Some(idx);
            }
        }
        None
    }

    #[must_use]
    fn effective_active_index(&self) -> Option<usize> {
        self.active_index
            .filter(|&i| self.is_segment_enabled(i))
            .or_else(|| {
                self.is_segment_enabled(self.selected)
                    .then_some(self.selected)
            })
            .or_else(|| self.first_enabled())
    }

    #[inline]
    #[must_use]
    fn focus_visible(&self) -> bool {
        self.has_enabled_segment()
            && self.focus_presence.is_direct()
            && matches!(self.focus_reason, Some(FocusReason::Keyboard))
    }

    #[must_use]
    fn enabled_segment_at_point(&self, pos: [f32; 2]) -> Option<usize> {
        self.segment_rects
            .iter()
            .position(|rect| rect.contains(pos))
            .filter(|&i| self.is_segment_enabled(i))
    }

    fn emit_change(&self, idx: usize) {
        if let Some(cb) = &self.on_change {
            cb(idx);
        }
    }

    fn navigate_to(&mut self, target: usize, prev_active: Option<usize>) -> InputEffect {
        let active_changed = self.active_index != Some(target);
        self.active_index = Some(target);
        if self.selected != target || prev_active != Some(target) {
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
                let Some(idx) = self.enabled_segment_at_point(pos) else {
                    return InputEffect::default();
                };
                self.hovered_index = Some(idx);
                self.pressed_index = Some(idx);
                self.active_index = Some(idx);
                InputEffect {
                    dirty: Dirty::RENDER,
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
                    .and_then(|pos| self.enabled_segment_at_point(pos));
                self.hovered_index = hovered;
                if hovered == Some(pressed) && self.is_segment_enabled(pressed) {
                    self.active_index = Some(pressed);
                    if self.selected != pressed {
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
                    .and_then(|pos| self.enabled_segment_at_point(pos));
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
        if !self.has_enabled_segment() || !self.focus_presence.is_direct() {
            return InputEffect::default();
        }
        if key.ctrl_held() || key.alt_held() || key.super_held() {
            return InputEffect::default();
        }

        match key.logical_key() {
            Key::Named(NamedKey::ArrowLeft) if matches!(key.state(), ElementState::Pressed(_)) => {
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
            Key::Named(NamedKey::ArrowRight) if matches!(key.state(), ElementState::Pressed(_)) => {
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
                    if self.selected != target {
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
                        if self.selected != target {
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
}

impl Widget for SegmentedControlWidget {
    type V = SegmentedControl;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let next_disabled: Vec<bool> = view.options.iter().map(|e| e.disabled).collect();
        let prev_layout = self.appearance.layout_style();
        let next_layout = view.appearance.layout_style();
        let layout_changed = self.segment_disabled.len() != next_disabled.len()
            || sanitize_non_negative(prev_layout.padding)
                != sanitize_non_negative(next_layout.padding)
            || prev_layout.segment_padding != next_layout.segment_padding;

        let selected_changed = self.selected != view.selected;
        let render_changed = selected_changed
            || self.disabled != view.disabled
            || self.segment_disabled != next_disabled
            || self.appearance != view.appearance;

        self.selected = view.selected;
        self.segment_disabled = next_disabled;
        self.disabled = view.disabled;
        self.appearance = view.appearance.clone();
        self.on_change = view.on_change.clone();

        if selected_changed {
            self.active_index = self
                .is_segment_enabled(self.selected)
                .then_some(self.selected);
        } else if self
            .active_index
            .is_some_and(|i| !self.is_segment_enabled(i))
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
                .is_some_and(|i| !self.is_segment_enabled(i))
            {
                self.hovered_index = None;
            }
            if self
                .pressed_index
                .is_some_and(|i| !self.is_segment_enabled(i))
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
        if self.has_enabled_segment() {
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
        self.enabled_segment_at_point(pos)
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

        let pad = self.track_padding();
        let seg_pad = self.appearance.layout_style().segment_padding;
        let child_constraints = Constraints::new(
            [0.0, Constraints::UNBOUNDED],
            [0.0, Constraints::UNBOUNDED],
            constraints.z,
        );

        let mut count = 0usize;
        let mut max_child_min_w = 0.0_f32;
        let mut max_child_pref_w = 0.0_f32;
        let mut max_child_min_h = 0.0_f32;
        let mut max_child_pref_h = 0.0_f32;

        children.for_each(|_, mut child| {
            let tm = child.measure(child_constraints, ctx);
            count += 1;
            max_child_min_w = max_child_min_w.max(tm.min.x);
            max_child_pref_w = max_child_pref_w.max(tm.preferred.x);
            max_child_min_h = max_child_min_h.max(tm.min.y);
            max_child_pref_h = max_child_pref_h.max(tm.preferred.y);
        });

        let seg_min_w = max_child_min_w + seg_pad.horizontal();
        let seg_pref_w = max_child_pref_w + seg_pad.horizontal();
        let min_w = 2.0 * pad + seg_min_w * count as f32;
        let pref_w = 2.0 * pad + seg_pref_w * count as f32;
        let min_h = 2.0 * pad + max_child_min_h + seg_pad.vertical();
        let pref_h = 2.0 * pad + max_child_pref_h + seg_pad.vertical();

        sanitize_measured(
            Bounds::xy(min_w, min_h),
            Bounds::xy(pref_w, pref_h),
            Bounds::xy(Constraints::UNBOUNDED, pref_h),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let count = children.len();
        let mut next_rects = Vec::with_capacity(count);
        if count > 0 {
            let pad = self.track_padding().min(bounds.x * 0.5).min(bounds.y * 0.5);
            let seg_pad = self.appearance.layout_style().segment_padding;
            let inner_w = (bounds.x - 2.0 * pad).max(0.0);
            let inner_h = (bounds.y - 2.0 * pad).max(0.0);
            let seg_w = inner_w / count as f32;
            let text_avail_w = (seg_w - seg_pad.horizontal()).max(0.0);
            let text_avail_h = (inner_h - seg_pad.vertical()).max(0.0);
            let child_constraints = Constraints::new(
                [0.0, text_avail_w],
                [0.0, text_avail_h],
                [0.0, bounds.z.max(0.0)],
            );

            let mut idx = 0usize;
            children.for_each(|_, mut child| {
                let seg_x = pad + idx as f32 * seg_w;
                let seg_y = pad;
                let tm = child.measure(child_constraints, ctx);
                let tw = resolve_axis_fit(text_avail_w, tm.min.x, tm.max.x);
                let th = resolve_axis_fit(text_avail_h, tm.min.y, tm.max.y);
                let tx = seg_x + seg_pad.left() + ((text_avail_w - tw) * 0.5).max(0.0);
                let ty = seg_y + seg_pad.top() + ((text_avail_h - th) * 0.5).max(0.0);

                child.layout(
                    Position {
                        bounds: Bounds::new(tw, th, tm.preferred.z),
                        affine: Matrix4::new_translation(&Vector3::new(tx, ty, 0.0)),
                    },
                    ctx,
                );

                next_rects.push(SegmentRect {
                    x: seg_x,
                    y: seg_y,
                    w: seg_w,
                    h: inner_h,
                });
                idx += 1;
            });
        }

        if self.segment_rects != next_rects {
            self.segment_rects = next_rects;
            LayoutEffect::RenderChanged
        } else {
            LayoutEffect::Unchanged
        }
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        if !has_positive_xy(bounds) || self.segment_rects.is_empty() {
            return draw;
        }
        let style = self.appearance.resolve(ctx);

        // 1. Outer track pill.
        let mut track = ShapeStyle::rounded_corners(style.radius).fill(style.track_bg);
        if !style.track_border.is_transparent() {
            track = track.stroke(1.0, style.track_border);
        }
        paint_visual_at(&track, bounds, [0.0, 0.0], ctx, &mut draw);

        let focus_visible = self.focus_visible();
        let active_cursor = self.effective_active_index();

        // 2. Per-segment hover tint, active pill fill, and focus-visible ring.
        for (i, rect) in self.segment_rects.iter().enumerate() {
            if rect.w <= 0.0 || rect.h <= 0.0 {
                continue;
            }
            let is_disabled = !self.is_segment_enabled(i);
            let is_selected = i == self.selected;
            let is_hovered = !is_disabled && self.hovered_index == Some(i);
            let is_pressed = !is_disabled
                && (self.pressed_index == Some(i)
                    || (self.space_pressed && active_cursor == Some(i)));
            let is_focused = focus_visible && active_cursor == Some(i);

            if is_selected {
                let fill = if is_disabled {
                    style.active_bg.lerp(style.track_bg, 0.55)
                } else if is_pressed {
                    style.active_bg.lerp(Color::BLACK, 0.14)
                } else if is_hovered {
                    style.active_bg.lerp(Color::WHITE, 0.08)
                } else {
                    style.active_bg
                };

                let mut pill = ShapeStyle::rounded_corners(style.segment_radius).fill(fill);
                if is_focused {
                    pill = pill.stroke(FOCUS_RING_WIDTH, style.focus_ring_color);
                } else if !is_disabled && !style.active_border.is_transparent() {
                    pill = pill.stroke(1.0, style.active_border);
                }
                paint_visual_at(&pill, Bounds::xy(rect.w, rect.h), [rect.x, rect.y], ctx, &mut draw);
            } else if is_hovered || is_pressed || is_focused {
                let mut pill = ShapeStyle::rounded_corners(style.segment_radius);
                if is_hovered || is_pressed {
                    let hover_fill = if is_pressed {
                        style.segment_hover_bg.lerp(Color::BLACK, 0.10)
                    } else {
                        style.segment_hover_bg
                    };
                    pill = pill.fill(hover_fill);
                }
                if is_focused {
                    pill = pill.stroke(FOCUS_RING_WIDTH, style.focus_ring_color);
                }
                paint_visual_at(&pill, Bounds::xy(rect.w, rect.h), [rect.x, rect.y], ctx, &mut draw);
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
    fn segmented_control_click_hover_and_disabled_segment() {
        let emitted = Arc::new(Mutex::new(Vec::new()));
        let emitted_c = Arc::clone(&emitted);

        let control = SegmentedControl::new(
            vec![
                SegmentOption::new("Day"),
                SegmentOption::new("Week").disabled(true),
                SegmentOption::new("Month"),
            ],
            0,
        )
        .key(22)
        .label("period-seg")
        .on_change(move |idx| emitted_c.lock().expect("lock").push(idx));

        assert_eq!(View::key(&control), Some(22));
        assert_eq!(View::label(&control), Some("period-seg"));
        assert!(format!("{control:?}").contains("SegmentedControl"));

        // Width 306 -> pad 3 on each side -> inner 300 -> 3 equal 100px segments:
        // [3..103], [103..203], [203..303].
        let (mut tree, mut services, env) = setup_tree(&control, Bounds::xy(306.0, 36.0));
        let mut device = DeviceEventState::default();

        // Hover over disabled middle segment -> Default cursor.
        move_mouse(&mut device, &mut tree, [150.0, 18.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Default);

        // Clicking disabled middle segment emits nothing.
        click_at(&mut device, &mut tree, [150.0, 18.0], env, &mut services);
        assert!(emitted.lock().expect("lock").is_empty());

        // Hover over enabled right segment -> Pointer cursor; clicking emits 2.
        move_mouse(&mut device, &mut tree, [250.0, 18.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Pointer);
        click_at(&mut device, &mut tree, [250.0, 18.0], env, &mut services);
        assert_eq!(*emitted.lock().expect("lock"), vec![2]);
    }

    #[test]
    fn segmented_control_keyboard_nav_skips_disabled_and_passes_modifiers() {
        let emitted = Arc::new(Mutex::new(Vec::new()));
        let bubbled = Arc::new(Mutex::new(Vec::new()));

        let make = |selected: usize| {
            let emitted_c = Arc::clone(&emitted);
            let bubbled_c = Arc::clone(&bubbled);
            KeyArea::new(
                SegmentedControl::new(
                    vec![
                        SegmentOption::new("List"),
                        SegmentOption::new("Grid").disabled(true),
                        SegmentOption::new("Board"),
                        SegmentOption::new("Table"),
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

        let (mut tree, mut services, env) = setup_tree(&make(0), Bounds::xy(320.0, 36.0));

        // Tab focuses the control.
        let tab = key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &tab, env, &mut services);

        // ArrowRight from 0 skips disabled 1 -> 2; End -> 3; ArrowRight wraps -> 0; ArrowLeft wraps -> 3; Home -> 0.
        for (key, expected) in [
            (NamedKey::ArrowRight, 2),
            (NamedKey::End, 3),
            (NamedKey::ArrowRight, 0),
            (NamedKey::ArrowLeft, 3),
            (NamedKey::Home, 0),
        ] {
            let ev = key_event(Key::Named(key), ElementState::Pressed(1), Modifiers::empty());
            let _ = input::input(&mut tree, &ev, env, &mut services);
            tree.update(&make(expected), env, &mut services);
            let _ = poll::poll(&mut tree, env, &mut services);
        }
        assert_eq!(*emitted.lock().expect("lock"), vec![2, 3, 0, 3, 0]);

        // Alt+Home and Ctrl+ArrowRight must pass through to parent KeyArea.
        bubbled.lock().expect("lock").clear();
        let alt_home = key_event(
            Key::Named(NamedKey::Home),
            ElementState::Pressed(1),
            Modifiers::ALT,
        );
        let _ = input::input(&mut tree, &alt_home, env, &mut services);
        let ctrl_right = key_event(
            Key::Named(NamedKey::ArrowRight),
            ElementState::Pressed(1),
            Modifiers::CONTROL,
        );
        let _ = input::input(&mut tree, &ctrl_right, env, &mut services);

        assert_eq!(emitted.lock().expect("lock").len(), 5);
        assert_eq!(bubbled.lock().expect("lock").len(), 2);
    }

    #[test]
    fn segmented_control_renders_track_active_pill_and_respects_palette_and_disabled() {
        let dark = SegmentedControlStyle::from_palette(&ControlPalette::dark());
        let light = SegmentedControlStyle::from_palette(&ControlPalette::light());
        assert_eq!(SegmentedControlStyle::default(), dark);
        assert_ne!(dark.track_bg, light.track_bg);

        let control = SegmentedControl::new(
            vec![SegmentOption::new("A"), SegmentOption::new("B")],
            1,
        )
        .palette(&ControlPalette::light());
        let (mut tree, mut services, env) = setup_tree(&control, Bounds::xy(200.0, 36.0));
        let scene = render::render(&mut tree, env, &mut services).expect("render");
        // Track (fill + border) + active pill (fill + border) >= 4 paint objects.
        assert!(scene.phases[0].objects.len() >= 4);

        // Disabled control ignores clicks.
        let emitted = Arc::new(Mutex::new(Vec::new()));
        let emitted_c = Arc::clone(&emitted);
        let disabled = SegmentedControl::new(
            vec![SegmentOption::new("A"), SegmentOption::new("B")],
            0,
        )
        .disabled(true)
        .on_change(move |i| emitted_c.lock().expect("lock").push(i));
        tree.update(&disabled, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 36.0), env, &mut services);
        let mut device = DeviceEventState::default();
        click_at(&mut device, &mut tree, [150.0, 18.0], env, &mut services);
        assert!(emitted.lock().expect("lock").is_empty());
    }

    #[test]
    fn segmented_control_inherits_provided_control_palette_and_respects_explicit_override() {
        use std::path::Path;

        use matcha_better_tree::provide::Provide;

        use crate::model::{GenericFamily, TextEngine};

        let setup_with_font = |view: &Provide<ControlPalette, SegmentedControl>| {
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
            layout::layout(&mut tree, Bounds::xy(200.0, 36.0), env, &mut services);
            (tree, services, env)
        };

        let dark = ControlPalette::dark();
        let light = ControlPalette::light();

        let make_inherited = || {
            SegmentedControl::new(
                vec![SegmentOption::new("Day"), SegmentOption::new("Month")],
                0,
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
        // Track (fill+border) + active pill (fill+border) + 2 segment labels = 6 objects.
        assert_eq!(dark_textures.len(), 6);

        tree.update(&Provide::new(light, make_inherited()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let light_textures: Vec<_> = render::render(&mut tree, env, &mut services)
            .expect("light")
            .phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        assert_eq!(light_textures.len(), 6);
        assert_ne!(light_textures[0], dark_textures[0], "track fill must update");
        assert_ne!(light_textures[1], dark_textures[1], "track border must update");
        assert_ne!(
            light_textures[5], dark_textures[5],
            "inactive segment label must update"
        );

        let make_explicit = || {
            SegmentedControl::new(
                vec![SegmentOption::new("Day"), SegmentOption::new("Month")],
                0,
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
