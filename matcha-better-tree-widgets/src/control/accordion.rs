//! Multi-section collapsible container ([`Accordion`], [`AccordionItem`], and [`AccordionStyle`]).
//!
//! `Accordion` groups related disclosure sections inside a single rounded container separated
//! by hairline dividers. It supports both single-exclusive mode ([`Accordion::single`]) and
//! multi-open mode ([`Accordion::multi`]) via an internal mode enum so invalid combinations
//! cannot occur. Keyboard navigation (`ArrowUp`, `ArrowDown`, `Home`, `End`, `Enter`, `Space`)
//! moves across enabled headers using the active-descendant pattern. Its retained `Widget`
//! stays private behind [`View::build`].

use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    AnyView, Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, FocusReason, HitPolicy,
    InputEffect, LayoutEffect, MeasureChildren, MouseRay, Paint, PointerCapture, PollEffect,
    PollInfo, Presence, Propagation, View, Widget, WidgetEvent,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};
use nalgebra::{Matrix4, Vector3};
use render_interface::unit_quad;

use crate::function::SharedCallback;
use crate::metrics::{
    EdgeInsets, sanitize_limit, sanitize_measured, sanitize_non_negative, sanitize_range,
};
use crate::model::resources::{has_positive_xy, solid_texture};
use crate::model::{
    Color, CornerRadius, FontWeight, PaintSink, ShapeStyle, TextEngine, TextStyle, TextVisual,
    TextWrap, Visual,
};

use super::collapsible::{build_chevron_paint, measure_wrapped_text, text_style_same_layout};
use super::style::{
    ControlPalette, FOCUS_RING_WIDTH, control_text_style, paint_visual_at, resolve_axis_fit,
};

const CHEVRON_BOX_SIZE: f32 = 12.0;
const CHEVRON_GAP: f32 = 8.0;
const DIVIDER_HEIGHT: f32 = 1.0;

/// Single section entry inside an [`Accordion`].
pub struct AccordionItem {
    /// Header title text displayed for this section.
    pub title: String,
    /// Disables pointer and keyboard toggling for this section when `true`.
    pub disabled: bool,
    content: Box<dyn AnyView>,
}

impl AccordionItem {
    /// Creates an enabled [`AccordionItem`] with `title` and `content` view.
    #[must_use]
    pub fn new(title: impl Into<String>, content: impl View) -> Self {
        Self {
            title: title.into(),
            disabled: false,
            content: Box::new(content),
        }
    }

    /// Marks this section as disabled (cannot be toggled via pointer or keyboard).
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }
}

impl fmt::Debug for AccordionItem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AccordionItem")
            .field("title", &self.title)
            .field("disabled", &self.disabled)
            .finish_non_exhaustive()
    }
}

/// Complete visual and spacing descriptor for [`Accordion`].
#[derive(Debug, Clone, PartialEq)]
pub struct AccordionStyle {
    /// Unified container surface fill color.
    pub background: Color,
    /// Container border width in logical pixels (default `1.0`).
    pub border_width: f32,
    /// Container border color.
    pub border_color: Color,
    /// Hairline divider color painted between adjacent sections.
    pub divider_color: Color,
    /// Container rounded corner radii (default `8.0` uniform).
    pub radius: CornerRadius,
    /// Header row background tint while hovered.
    pub header_hover_bg: Color,
    /// Header row background tint while pressed.
    pub header_pressed_bg: Color,
    /// Inner padding around each section's header row (default `12.0` horizontal, `10.0` vertical).
    pub header_padding: EdgeInsets,
    /// Inner padding surrounding each expanded section's content (default `0.0` top, `12.0` right/bottom/left).
    pub content_padding: EdgeInsets,
    /// Fill color of the rotated disclosure chevron while enabled.
    pub chevron_color: Color,
    /// Typography used for enabled section header titles.
    pub text_style: TextStyle,
    /// Foreground color used for disabled section header titles and chevrons.
    pub disabled_text_color: Color,
    /// Keyboard focus-visible outline color drawn around the focused section header.
    pub focus_ring_color: Color,
}

impl AccordionStyle {
    /// Derives an [`AccordionStyle`] from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            background: palette.surface_subtle,
            border_width: 1.0,
            border_color: palette.border,
            divider_color: palette.border,
            radius: CornerRadius::all(8.0),
            header_hover_bg: palette.surface_hover,
            header_pressed_bg: palette.surface_pressed,
            header_padding: EdgeInsets::symmetric(12.0, 10.0),
            content_padding: EdgeInsets::only(0.0, 12.0, 12.0, 12.0),
            chevron_color: palette.text_muted,
            text_style: control_text_style(palette.text).font_weight(FontWeight::SEMI_BOLD),
            disabled_text_color: palette.disabled_fg,
            focus_ring_color: palette.focus_ring,
        }
    }
}

impl Default for AccordionStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::dark())
    }
}

#[derive(Clone)]
enum AccordionMode {
    Single {
        open: Option<usize>,
        collapsible: bool,
        on_change: Option<SharedCallback<Option<usize>>>,
    },
    Multi {
        open: Vec<usize>,
        on_change: Option<SharedCallback<Vec<usize>>>,
    },
}

impl AccordionMode {
    #[must_use]
    fn is_open(&self, index: usize) -> bool {
        match self {
            Self::Single { open, .. } => *open == Some(index),
            Self::Multi { open, .. } => open.contains(&index),
        }
    }

    #[must_use]
    fn same_open_state(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Single { open: a, .. }, Self::Single { open: b, .. }) => a == b,
            (Self::Multi { open: a, .. }, Self::Multi { open: b, .. }) => a == b,
            _ => false,
        }
    }

    fn emit_toggle(&self, index: usize) {
        match self {
            Self::Single {
                open,
                collapsible,
                on_change,
            } => {
                let next = if *open == Some(index) {
                    if *collapsible {
                        None
                    } else {
                        return;
                    }
                } else {
                    Some(index)
                };
                if let Some(cb) = on_change {
                    cb(next);
                }
            }
            Self::Multi { open, on_change } => {
                let mut next = open.clone();
                if next.contains(&index) {
                    next.retain(|&v| v != index);
                } else {
                    next.push(index);
                }
                next.sort_unstable();
                next.dedup();
                if let Some(cb) = on_change {
                    cb(next);
                }
            }
        }
    }
}

impl fmt::Debug for AccordionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Single {
                open,
                collapsible,
                on_change,
            } => f
                .debug_struct("Single")
                .field("open", open)
                .field("collapsible", collapsible)
                .field("has_on_change", &on_change.is_some())
                .finish(),
            Self::Multi { open, on_change } => f
                .debug_struct("Multi")
                .field("open", open)
                .field("has_on_change", &on_change.is_some())
                .finish(),
        }
    }
}

struct AccordionSection {
    title: String,
    panel: AccordionPanelSlot,
    disabled: bool,
}

/// Multi-section collapsible container supporting single-exclusive ([`Accordion::single`])
/// and multi-open ([`Accordion::multi`]) disclosure modes.
pub struct Accordion {
    mode: AccordionMode,
    sections: Vec<AccordionSection>,
    explicit_style: Option<AccordionStyle>,
    key: Option<u64>,
    label: Option<String>,
}

impl Accordion {
    /// Creates an exclusive single-open `Accordion` controlled by `open`.
    ///
    /// By default, clicking the currently open header collapses it to `None`
    /// (see [`Accordion::collapsible`]).
    #[must_use]
    pub fn single(open: Option<usize>) -> Self {
        Self {
            mode: AccordionMode::Single {
                open,
                collapsible: true,
                on_change: None,
            },
            sections: Vec::new(),
            explicit_style: None,
            key: None,
            label: None,
        }
    }

    /// Creates a multi-open `Accordion` where every section in `open` is expanded independently.
    #[must_use]
    pub fn multi(open: impl Into<Vec<usize>>) -> Self {
        let mut normalized = open.into();
        normalized.sort_unstable();
        normalized.dedup();
        Self {
            mode: AccordionMode::Multi {
                open: normalized,
                on_change: None,
            },
            sections: Vec::new(),
            explicit_style: None,
            key: None,
            label: None,
        }
    }

    /// Controls whether clicking the currently open section in [`Accordion::single`] mode
    /// is allowed to close it back to `None` (default `true`).
    #[must_use]
    pub fn collapsible(mut self, collapsible: bool) -> Self {
        if let AccordionMode::Single {
            collapsible: flag, ..
        } = &mut self.mode
        {
            *flag = collapsible;
        }
        self
    }

    /// Appends an enabled section with `title` and `content` view.
    #[must_use]
    pub fn item(self, title: impl Into<String>, content: impl View) -> Self {
        self.accordion_item(AccordionItem::new(title, content))
    }

    /// Appends a configured [`AccordionItem`] (supporting disabled state).
    #[must_use]
    pub fn accordion_item(mut self, item: AccordionItem) -> Self {
        let index = self.sections.len();
        let panel = AccordionPanelSlot {
            index,
            content: item.content,
        };
        self.sections.push(AccordionSection {
            title: item.title,
            panel,
            disabled: item.disabled,
        });
        self
    }

    /// Replaces the [`AccordionStyle`].
    #[must_use]
    pub fn style(mut self, style: AccordionStyle) -> Self {
        self.explicit_style = Some(style);
        self
    }

    /// Applies an [`AccordionStyle`] derived from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(AccordionStyle::from_palette(palette))
    }

    /// Registers the selection callback for [`Accordion::single`] mode.
    #[must_use]
    pub fn on_change(
        mut self,
        handler: impl Fn(Option<usize>) + utils::MaybeSendSync + 'static,
    ) -> Self {
        if let AccordionMode::Single { on_change, .. } = &mut self.mode {
            *on_change = Some(Arc::new(handler));
        }
        self
    }

    /// Registers the open-indices callback for [`Accordion::multi`] mode.
    #[must_use]
    pub fn on_change_multi(
        mut self,
        handler: impl Fn(Vec<usize>) + utils::MaybeSendSync + 'static,
    ) -> Self {
        if let AccordionMode::Multi { on_change, .. } = &mut self.mode {
            *on_change = Some(Arc::new(handler));
        }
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

impl fmt::Debug for Accordion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Accordion")
            .field("mode", &self.mode)
            .field("section_count", &self.sections.len())
            .field("explicit_style", &self.explicit_style)
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl View for Accordion {
    type ChildData = usize;

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        let titles: Vec<String> = self.sections.iter().map(|s| s.title.clone()).collect();
        let disabled: Vec<bool> = self.sections.iter().map(|s| s.disabled).collect();
        let initial_focus = disabled.iter().position(|&d| !d).unwrap_or(0);
        AccordionWidget {
            mode: self.mode.clone(),
            titles,
            disabled,
            explicit_style: self.explicit_style.clone(),
            header_rects: Vec::new(),
            divider_ys: Vec::new(),
            font_version: None,
            focused_index: initial_focus,
            hovered_header: None,
            pressed_header: None,
            pointer_inside_pressed: false,
            space_pressed: false,
            focus_presence: Presence::None,
            focus_reason: None,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, Self::ChildData>) {
        for (index, section) in self.sections.iter().enumerate() {
            if self.mode.is_open(index) {
                children.child_with(&section.panel, index);
            }
        }
    }
}

struct AccordionPanelSlot {
    index: usize,
    content: Box<dyn AnyView>,
}

impl View for AccordionPanelSlot {
    type ChildData = ();

    fn key(&self) -> Option<u64> {
        Some((self.index as u64) * 2 + 1)
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        AccordionPanelSlotWidget
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(self.content.as_ref());
    }
}

struct AccordionPanelSlotWidget;

impl Widget for AccordionPanelSlotWidget {
    type V = AccordionPanelSlot;

    fn update(&mut self, _view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        Dirty::empty()
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::PASSTHROUGH
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let mut out = Measured::default();
        children.for_each(|_, mut child| {
            out = child.measure(constraints, ctx);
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

    fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
        Draw::default()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct HeaderRect {
    index: usize,
    y: f32,
    height: f32,
    title_rect: Option<[f32; 4]>,
}

impl HeaderRect {
    #[inline]
    #[must_use]
    fn contains_y(self, y: f32) -> bool {
        y.is_finite() && y >= self.y && y <= self.y + self.height
    }
}

struct AccordionWidget {
    mode: AccordionMode,
    titles: Vec<String>,
    disabled: Vec<bool>,
    explicit_style: Option<AccordionStyle>,
    header_rects: Vec<HeaderRect>,
    divider_ys: Vec<f32>,
    font_version: Option<(u64, u64)>,
    focused_index: usize,
    hovered_header: Option<usize>,
    pressed_header: Option<usize>,
    pointer_inside_pressed: bool,
    space_pressed: bool,
    focus_presence: Presence,
    focus_reason: Option<FocusReason>,
}

impl AccordionWidget {
    #[must_use]
    fn resolve_style(&self, ctx: &mut Context<'_>) -> Cow<'_, AccordionStyle> {
        match &self.explicit_style {
            Some(style) => Cow::Borrowed(style),
            None => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                Cow::Owned(AccordionStyle::from_palette(&palette))
            }
        }
    }

    #[inline]
    #[must_use]
    fn divider_height(style: &AccordionStyle) -> f32 {
        if style.divider_color.is_transparent() {
            0.0
        } else {
            DIVIDER_HEIGHT
        }
    }

    #[inline]
    #[must_use]
    fn has_enabled_section(&self) -> bool {
        self.disabled.iter().any(|&disabled| !disabled)
    }

    #[inline]
    #[must_use]
    fn is_enabled(&self, index: usize) -> bool {
        self.disabled.get(index).is_some_and(|&disabled| !disabled)
    }

    #[inline]
    #[must_use]
    fn focus_visible(&self) -> bool {
        self.has_enabled_section()
            && self.focus_presence.is_direct()
            && matches!(self.focus_reason, Some(FocusReason::Keyboard))
    }

    #[inline]
    #[must_use]
    fn current_capture(&self) -> PointerCapture {
        if self.pressed_header.is_some() {
            PointerCapture::Shared
        } else {
            PointerCapture::None
        }
    }

    fn clamp_focus_to_enabled(&mut self) {
        if !self.is_enabled(self.focused_index)
            && let Some(first) = self.first_enabled()
        {
            self.focused_index = first;
        }
    }

    #[must_use]
    fn header_at(&self, bounds: Bounds, pos: [f32; 2]) -> Option<usize> {
        let [x, y] = pos;
        if !x.is_finite() || !y.is_finite() || !(0.0..=bounds.x).contains(&x) {
            return None;
        }
        self.header_rects
            .iter()
            .find(|rect| rect.contains_y(y))
            .map(|rect| rect.index)
    }

    #[must_use]
    fn enabled_header_at(&self, bounds: Bounds, ray: MouseRay) -> Option<usize> {
        let pos = ray.intersect_xy()?;
        let idx = self.header_at(bounds, pos)?;
        self.is_enabled(idx).then_some(idx)
    }

    #[must_use]
    fn first_enabled(&self) -> Option<usize> {
        self.disabled.iter().position(|&disabled| !disabled)
    }

    #[must_use]
    fn last_enabled(&self) -> Option<usize> {
        self.disabled.iter().rposition(|&disabled| !disabled)
    }

    #[must_use]
    fn next_enabled(&self, from: usize) -> Option<usize> {
        let len = self.disabled.len();
        if len == 0 {
            return None;
        }
        let start = from.min(len - 1);
        for offset in 1..=len {
            let idx = (start + offset) % len;
            if self.is_enabled(idx) {
                return Some(idx);
            }
        }
        None
    }

    #[must_use]
    fn prev_enabled(&self, from: usize) -> Option<usize> {
        let len = self.disabled.len();
        if len == 0 {
            return None;
        }
        let start = from.min(len - 1);
        for offset in 1..=len {
            let idx = (start + len - offset) % len;
            if self.is_enabled(idx) {
                return Some(idx);
            }
        }
        None
    }

    fn header_corners(&self, style: &AccordionStyle, index: usize, inset: f32) -> CornerRadius {
        let is_first = index == 0;
        let is_last_closed =
            index + 1 == self.disabled.len() && !self.mode.is_open(index);
        let tl = if is_first {
            (style.radius.top_left() - inset).max(0.0)
        } else {
            0.0
        };
        let tr = if is_first {
            (style.radius.top_right() - inset).max(0.0)
        } else {
            0.0
        };
        let br = if is_last_closed {
            (style.radius.bottom_right() - inset).max(0.0)
        } else {
            0.0
        };
        let bl = if is_last_closed {
            (style.radius.bottom_left() - inset).max(0.0)
        } else {
            0.0
        };
        CornerRadius::new(tl, tr, br, bl)
    }

    fn surface_shape(style: &AccordionStyle) -> ShapeStyle {
        let mut shape = ShapeStyle::rounded_corners(style.radius).fill(style.background);
        let bw = sanitize_non_negative(style.border_width);
        if bw > 0.0 && !style.border_color.is_transparent() {
            shape = shape.stroke(bw, style.border_color);
        }
        shape
    }

    fn handle_mouse(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        mouse_event: Option<MouseInput>,
    ) -> InputEffect {
        let prev = self.visual_snapshot();

        match mouse_event {
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(_),
                button: MouseLogicalButton::Primary,
            }) => {
                let Some(idx) = event
                    .mouse_ray()
                    .and_then(|ray| self.enabled_header_at(bounds, ray))
                else {
                    return InputEffect::default();
                };
                self.focused_index = idx;
                self.hovered_header = Some(idx);
                self.pressed_header = Some(idx);
                self.pointer_inside_pressed = true;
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
                if self.pressed_header.is_none() {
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
                let Some(pressed) = self.pressed_header.take() else {
                    return InputEffect::default();
                };
                self.pointer_inside_pressed = false;
                let hit = event
                    .mouse_ray()
                    .and_then(|ray| self.enabled_header_at(bounds, ray));
                self.hovered_header = hit;
                let dirty = self.dirty_since(prev);
                if hit == Some(pressed) && self.is_enabled(pressed) {
                    self.mode.emit_toggle(pressed);
                }
                InputEffect {
                    dirty,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            None | Some(MouseInput::Moved { .. }) => {
                let hit = event
                    .mouse_ray()
                    .and_then(|ray| self.enabled_header_at(bounds, ray));
                self.hovered_header = hit;
                if let Some(pressed) = self.pressed_header {
                    self.pointer_inside_pressed = hit == Some(pressed);
                }
                InputEffect {
                    dirty: self.dirty_since(prev),
                    propagation: Propagation::Continue,
                    capture: self.current_capture(),
                }
            }
            _ => InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Continue,
                capture: self.current_capture(),
            },
        }
    }

    fn handle_keyboard(&mut self, key: &KeyInput) -> InputEffect {
        if !self.has_enabled_section() || !self.focus_presence.is_direct() {
            return InputEffect::default();
        }
        if key.ctrl_held() || key.alt_held() || key.super_held() {
            return InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Continue,
                capture: self.current_capture(),
            };
        }

        self.clamp_focus_to_enabled();
        let prev = self.visual_snapshot();

        match key.logical_key() {
            Key::Named(NamedKey::ArrowDown) if matches!(key.state(), ElementState::Pressed(_)) => {
                if let Some(next) = self.next_enabled(self.focused_index) {
                    self.focused_index = next;
                }
                return InputEffect {
                    dirty: self.dirty_since(prev),
                    propagation: Propagation::Stop,
                    capture: self.current_capture(),
                };
            }
            Key::Named(NamedKey::ArrowUp) if matches!(key.state(), ElementState::Pressed(_)) => {
                if let Some(prev_idx) = self.prev_enabled(self.focused_index) {
                    self.focused_index = prev_idx;
                }
                return InputEffect {
                    dirty: self.dirty_since(prev),
                    propagation: Propagation::Stop,
                    capture: self.current_capture(),
                };
            }
            Key::Named(NamedKey::Home) if matches!(key.state(), ElementState::Pressed(_)) => {
                if let Some(first) = self.first_enabled() {
                    self.focused_index = first;
                }
                return InputEffect {
                    dirty: self.dirty_since(prev),
                    propagation: Propagation::Stop,
                    capture: self.current_capture(),
                };
            }
            Key::Named(NamedKey::End) if matches!(key.state(), ElementState::Pressed(_)) => {
                if let Some(last) = self.last_enabled() {
                    self.focused_index = last;
                }
                return InputEffect {
                    dirty: self.dirty_since(prev),
                    propagation: Propagation::Stop,
                    capture: self.current_capture(),
                };
            }
            Key::Named(NamedKey::Enter) if matches!(key.state(), ElementState::Pressed(_)) => {
                if !key.is_repeat() && self.is_enabled(self.focused_index) {
                    self.mode.emit_toggle(self.focused_index);
                }
                return InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture: self.current_capture(),
                };
            }
            Key::Character(text) if text == " " => match key.state() {
                ElementState::Pressed(_) => {
                    if !key.is_repeat() {
                        self.space_pressed = true;
                        return InputEffect {
                            dirty: self.dirty_since(prev),
                            propagation: Propagation::Stop,
                            capture: self.current_capture(),
                        };
                    } else if self.space_pressed {
                        return InputEffect {
                            dirty: Dirty::empty(),
                            propagation: Propagation::Stop,
                            capture: self.current_capture(),
                        };
                    }
                }
                ElementState::Released(_) if self.space_pressed => {
                    self.space_pressed = false;
                    let dirty = self.dirty_since(prev);
                    if self.is_enabled(self.focused_index) {
                        self.mode.emit_toggle(self.focused_index);
                    }
                    return InputEffect {
                        dirty,
                        propagation: Propagation::Stop,
                        capture: self.current_capture(),
                    };
                }
                _ => {}
            },
            _ => {}
        }

        InputEffect {
            dirty: Dirty::empty(),
            propagation: Propagation::Continue,
            capture: self.current_capture(),
        }
    }

    #[inline]
    fn visual_snapshot(&self) -> (usize, Option<usize>, Option<usize>, bool, bool, bool) {
        (
            self.focused_index,
            self.hovered_header,
            self.pressed_header,
            self.pointer_inside_pressed,
            self.space_pressed,
            self.focus_visible(),
        )
    }

    #[inline]
    fn dirty_since(&self, prev: (usize, Option<usize>, Option<usize>, bool, bool, bool)) -> Dirty {
        if self.visual_snapshot() != prev {
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }
}

impl Widget for AccordionWidget {
    type V = Accordion;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let next_titles: Vec<String> = view.sections.iter().map(|s| s.title.clone()).collect();
        let next_disabled: Vec<bool> = view.sections.iter().map(|s| s.disabled).collect();
        let open_changed = !self.mode.same_open_state(&view.mode);

        let style_layout_changed = match (&self.explicit_style, &view.explicit_style) {
            (None, None) => false,
            (Some(old), Some(new)) => {
                old.divider_color.is_transparent() != new.divider_color.is_transparent()
                    || old.header_padding != new.header_padding
                    || old.content_padding != new.content_padding
                    || !text_style_same_layout(&old.text_style, &new.text_style)
            }
            // Switching between inherited and explicit styles may alter divider transparency or metrics.
            _ => true,
        };
        let layout_changed = open_changed
            || style_layout_changed
            || self.titles != next_titles
            || self.disabled.len() != next_disabled.len();
        let render_changed = layout_changed
            || self.disabled != next_disabled
            || self.explicit_style != view.explicit_style;

        self.mode = view.mode.clone();
        self.titles = next_titles;
        self.disabled = next_disabled;
        self.explicit_style = view.explicit_style.clone();

        self.clamp_focus_to_enabled();
        if let Some(pressed) = self.pressed_header
            && !self.is_enabled(pressed)
        {
            self.pressed_header = None;
            self.pointer_inside_pressed = false;
        }
        if let Some(hovered) = self.hovered_header
            && !self.is_enabled(hovered)
        {
            self.hovered_header = None;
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

    fn poll(&mut self, info: PollInfo, ctx: &mut Context<'_>) -> PollEffect {
        let mut effect = info.phase.default_effect();
        if self.titles.iter().any(|t| !t.is_empty())
            && let Some(engine) = ctx.resource::<TextEngine>()
        {
            let version = engine.version();
            if self.font_version.is_some() && self.font_version != Some(version) {
                self.font_version = Some(version);
                match &mut effect {
                    PollEffect::Keep { dirty, .. } | PollEffect::Enter { dirty, .. } => {
                        *dirty |= Dirty::LAYOUT | Dirty::RENDER;
                    }
                    PollEffect::FinishExit => {}
                }
            }
        }
        effect
    }

    fn input(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        _ctx: &mut Context<'_>,
    ) -> InputEffect {
        match event.event() {
            DeviceEventData::MouseInput {
                event: mouse_event, ..
            } => self.handle_mouse(bounds, event, *mouse_event),
            DeviceEventData::Keyboard(key) => self.handle_keyboard(key),
            _ => InputEffect::default(),
        }
    }

    fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
        let prev = self.visual_snapshot();
        match event {
            WidgetEvent::HoverChanged(presence) => {
                if !presence.is_direct() {
                    self.hovered_header = None;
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
                if presence.is_direct() {
                    self.clamp_focus_to_enabled();
                } else {
                    self.space_pressed = false;
                }
            }
            WidgetEvent::CaptureLost => {
                self.pressed_header = None;
                self.pointer_inside_pressed = false;
            }
        }
        self.dirty_since(prev)
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::OPAQUE
    }

    fn focus_policy(&self) -> FocusPolicy {
        if self.has_enabled_section() {
            FocusPolicy::TabStop
        } else {
            FocusPolicy::None
        }
    }

    fn cursor(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> Option<CursorIcon> {
        self.enabled_header_at(bounds, ray)
            .map(|_| CursorIcon::Pointer)
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> bool {
        has_positive_xy(bounds)
            && bounds.z >= 0.0
            && ray
                .intersect_xy()
                .is_some_and(|pos| self.header_at(bounds, pos).is_some())
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, usize>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        if self.titles.is_empty() {
            return Measured::exact(Bounds::default());
        }

        let style = self.resolve_style(ctx);
        let hpad = style.header_padding;
        let cpad = style.content_padding;
        let header_overhead_x = hpad.left() + CHEVRON_BOX_SIZE + CHEVRON_GAP + hpad.right();
        let divider_h = Self::divider_height(&style);
        let [cx_min, cx_max] = sanitize_range(constraints.x);
        let cy_max = sanitize_limit(constraints.y[1]);

        let header_x_max = if cx_max.is_finite() {
            (cx_max - header_overhead_x).max(0.0)
        } else {
            Constraints::UNBOUNDED
        };

        let engine = ctx.get_or_init_resource(TextEngine::new);
        let mut min_x = 0.0_f32;
        let mut pref_x = 0.0_f32;
        let mut min_y = 0.0_f32;
        let mut pref_y = 0.0_f32;
        let mut max_y = 0.0_f32;
        let mut max_y_unbounded = false;
        let mut max_z = 0.0_f32;

        let mut next_section = 0_usize;
        let mut measure_headers_through = |target_inclusive: usize,
                                           min_x: &mut f32,
                                           pref_x: &mut f32,
                                           min_y: &mut f32,
                                           pref_y: &mut f32,
                                           max_y: &mut f32,
                                           max_z: &mut f32| {
            while next_section <= target_inclusive && next_section < self.titles.len() {
                if next_section > 0 {
                    *min_y += divider_h;
                    *pref_y += divider_h;
                    *max_y += divider_h;
                }
                let tm = measure_wrapped_text(
                    &engine,
                    &self.titles[next_section],
                    &style.text_style,
                    header_x_max,
                );
                let row_min_h = tm.min.y.max(CHEVRON_BOX_SIZE) + hpad.vertical();
                let row_pref_h = tm.preferred.y.max(CHEVRON_BOX_SIZE) + hpad.vertical();
                *min_x = min_x.max(header_overhead_x + tm.min.x);
                *pref_x = pref_x.max(header_overhead_x + tm.preferred.x);
                *min_y += row_min_h;
                *pref_y += row_pref_h;
                *max_y += row_pref_h;
                *max_z = max_z.max(tm.preferred.z);
                next_section += 1;
            }
        };

        children.for_each(|&panel_idx, mut child| {
            measure_headers_through(
                panel_idx,
                &mut min_x,
                &mut pref_x,
                &mut min_y,
                &mut pref_y,
                &mut max_y,
                &mut max_z,
            );
            let rem_y = if cy_max.is_finite() {
                (cy_max - pref_y).max(0.0)
            } else {
                Constraints::UNBOUNDED
            };
            let content_outer = Constraints::new([cx_min, cx_max], [0.0, rem_y], constraints.z);
            let content_inner = cpad.deflate_constraints(content_outer);
            let cm = cpad.inflate_measured(child.measure(content_inner, ctx));
            min_x = min_x.max(cm.min.x);
            pref_x = pref_x.max(cm.preferred.x);
            min_y += cm.min.y;
            pref_y += cm.preferred.y;
            if cm.max.y.is_finite() {
                max_y += cm.max.y;
            } else {
                max_y_unbounded = true;
            }
            max_z = max_z.max(cm.preferred.z);
        });

        if !self.titles.is_empty() {
            measure_headers_through(
                self.titles.len() - 1,
                &mut min_x,
                &mut pref_x,
                &mut min_y,
                &mut pref_y,
                &mut max_y,
                &mut max_z,
            );
        }

        let final_max_y = if max_y_unbounded {
            Constraints::UNBOUNDED
        } else {
            max_y
        };
        sanitize_measured(
            Bounds::new(min_x, min_y, max_z),
            Bounds::new(pref_x, pref_y, max_z),
            Bounds::new(Constraints::UNBOUNDED, final_max_y, max_z),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, usize>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let style = self.resolve_style(ctx).into_owned();
        let hpad = style.header_padding;
        let cpad = style.content_padding;
        let title_x = hpad.left() + CHEVRON_BOX_SIZE + CHEVRON_GAP;
        let avail_w = bounds.x.max(0.0);
        let avail_h = bounds.y.max(0.0);
        let title_avail_w = (avail_w - title_x - hpad.right()).max(0.0);
        let content_avail_w = (avail_w - cpad.horizontal()).max(0.0);
        let z_range = [0.0, bounds.z.max(0.0)];
        let divider_h = Self::divider_height(&style);

        let engine = if self.titles.iter().any(|t| !t.is_empty()) {
            let eng = ctx.get_or_init_resource(TextEngine::new);
            self.font_version = Some(eng.version());
            Some(eng)
        } else {
            None
        };

        let mut next_headers = Vec::with_capacity(self.titles.len());
        let mut next_dividers = Vec::with_capacity(self.titles.len().saturating_sub(1));
        let mut cursor_y = 0.0_f32;
        let mut next_section = 0_usize;

        let layout_headers_through =
            |target_inclusive: usize,
             next_section: &mut usize,
             cursor_y: &mut f32,
             next_headers: &mut Vec<HeaderRect>,
             next_dividers: &mut Vec<f32>| {
                while *next_section <= target_inclusive && *next_section < self.titles.len() {
                    let index = *next_section;
                    if !next_headers.is_empty() && divider_h > 0.0 {
                        next_dividers.push(*cursor_y);
                        *cursor_y += divider_h;
                    }
                    let rem_h = (avail_h - *cursor_y).max(0.0);
                    let title = &self.titles[index];
                    let (header_h, title_rect) = if let (false, Some(eng)) =
                        (title.is_empty(), engine.as_deref())
                    {
                        let tm = measure_wrapped_text(eng, title, &style.text_style, title_avail_w);
                        let header_h =
                            (tm.preferred.y.max(CHEVRON_BOX_SIZE) + hpad.vertical()).min(rem_h);
                        let tw = resolve_axis_fit(title_avail_w, tm.min.x, tm.max.x);
                        let th = resolve_axis_fit(
                            (header_h - hpad.vertical()).max(0.0),
                            tm.min.y,
                            tm.max.y,
                        );
                        let ty = *cursor_y + ((header_h - th) * 0.5).max(0.0);
                        (header_h, Some([title_x, ty, tw, th]))
                    } else {
                        let header_h = (CHEVRON_BOX_SIZE + hpad.vertical()).min(rem_h);
                        (header_h, None)
                    };

                    next_headers.push(HeaderRect {
                        index,
                        y: *cursor_y,
                        height: header_h,
                        title_rect,
                    });
                    *cursor_y += header_h;
                    *next_section += 1;
                }
            };

        children.for_each(|&panel_idx, mut child| {
            layout_headers_through(
                panel_idx,
                &mut next_section,
                &mut cursor_y,
                &mut next_headers,
                &mut next_dividers,
            );
            let rem_h = (avail_h - cursor_y).max(0.0);
            let inner_max_h = (rem_h - cpad.vertical()).max(0.0);
            let content_constraints =
                Constraints::new([0.0, content_avail_w], [0.0, inner_max_h], z_range);
            let cm = child.measure(content_constraints, ctx);
            let ch = cm.preferred.y.min(inner_max_h).max(0.0);
            let section_h = (ch + cpad.vertical()).min(rem_h);

            child.layout(
                Position {
                    bounds: Bounds::new(content_avail_w, ch, cm.preferred.z),
                    affine: Matrix4::new_translation(&Vector3::new(
                        cpad.left(),
                        cursor_y + cpad.top(),
                        0.0,
                    )),
                },
                ctx,
            );
            cursor_y += section_h;
        });

        if !self.titles.is_empty() {
            layout_headers_through(
                self.titles.len() - 1,
                &mut next_section,
                &mut cursor_y,
                &mut next_headers,
                &mut next_dividers,
            );
        }

        if self.header_rects != next_headers || self.divider_ys != next_dividers {
            self.header_rects = next_headers;
            self.divider_ys = next_dividers;
            LayoutEffect::RenderChanged
        } else {
            LayoutEffect::Unchanged
        }
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        if !has_positive_xy(bounds) {
            return draw;
        }

        let style = self.resolve_style(ctx);
        Self::surface_shape(&style).paint(bounds, ctx, &mut PaintSink::new(&mut draw));

        let bw = if !style.border_color.is_transparent() {
            sanitize_non_negative(style.border_width)
        } else {
            0.0
        };
        let focus_visible = self.focus_visible();

        // Hairline dividers between sections.
        if !style.divider_color.is_transparent() {
            let line_w = (bounds.x - 2.0 * bw).max(0.0);
            if line_w > 0.0 {
                let tex = solid_texture(style.divider_color, ctx);
                for &y in &self.divider_ys {
                    let transform = Matrix4::new_translation(&Vector3::new(bw, y, 0.0))
                        * Matrix4::new_nonuniform_scaling(&Vector3::new(
                            line_w,
                            DIVIDER_HEIGHT,
                            1.0,
                        ));
                    draw.color.push(Paint {
                        mesh: unit_quad(),
                        texture: tex.clone(),
                        transform,
                        opacity: 1.0,
                        mask: None,
                        reads_backdrop: false,
                    });
                }
            }
        }

        // Per-header hover/press fills, focus rings, rotated chevrons, and titles.
        for rect in &self.header_rects {
            if rect.height <= 0.0 {
                continue;
            }
            let idx = rect.index;
            let disabled = !self.is_enabled(idx);
            let is_open = self.mode.is_open(idx);
            let is_pressed = !disabled
                && ((self.pressed_header == Some(idx) && self.pointer_inside_pressed)
                    || (self.space_pressed && self.focused_index == idx));
            let is_hovered = !disabled && self.hovered_header == Some(idx);

            let fill = if is_pressed {
                style.header_pressed_bg
            } else if is_hovered {
                style.header_hover_bg
            } else {
                Color::TRANSPARENT
            };

            if !fill.is_transparent() {
                let top_inset = if idx == 0 { bw } else { 0.0 };
                let bottom_inset = if idx + 1 == self.disabled.len() && !is_open {
                    bw
                } else {
                    0.0
                };
                let fw = (bounds.x - 2.0 * bw).max(0.0);
                let fh = (rect.height - top_inset - bottom_inset).max(0.0);
                if fw > 0.0 && fh > 0.0 {
                    let shape = ShapeStyle::rounded_corners(self.header_corners(&style, idx, bw))
                        .fill(fill);
                    paint_visual_at(
                        &shape,
                        Bounds::xy(fw, fh),
                        [bw, rect.y + top_inset],
                        ctx,
                        &mut draw,
                    );
                }
            }

            if focus_visible
                && self.focused_index == idx
                && !style.focus_ring_color.is_transparent()
            {
                let ring = ShapeStyle::rounded_corners(self.header_corners(&style, idx, 0.0))
                    .stroke(FOCUS_RING_WIDTH, style.focus_ring_color);
                paint_visual_at(
                    &ring,
                    Bounds::xy(bounds.x, rect.height),
                    [0.0, rect.y],
                    ctx,
                    &mut draw,
                );
            }

            let chevron_color = if disabled {
                style.disabled_text_color
            } else {
                style.chevron_color
            };
            if !chevron_color.is_transparent() {
                let cx = style.header_padding.left();
                let cy = rect.y + ((rect.height - CHEVRON_BOX_SIZE) * 0.5).max(0.0);
                if let Some(paint) =
                    build_chevron_paint(CHEVRON_BOX_SIZE, [cx, cy], is_open, chevron_color, ctx)
                {
                    draw.color.push(paint);
                }
            }

            if let Some(title) = self.titles.get(idx)
                && !title.is_empty()
                && let Some([tx, ty, tw, th]) = rect.title_rect
                && tw > 0.0
                && th > 0.0
            {
                let title_style = if disabled {
                    style.text_style.clone().color(style.disabled_text_color)
                } else {
                    style.text_style.clone()
                };
                let visual = TextVisual::new(title)
                    .style(title_style)
                    .wrap(TextWrap::Wrap);
                paint_visual_at(&visual, Bounds::xy(tw, th), [tx, ty], ctx, &mut draw);
            }
        }

        draw
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::marker::PhantomData;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::pass::{input, layout, poll, render};
    use matcha_better_tree::provide::Provide;
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
    use matcha_window::event::device_event::{
        Code, DeviceEventData, DeviceEventState, ElementState, Key, KeyInput, KeyboardState,
        Location, Modifiers, MouseInput, NamedKey,
    };

    use crate::model::Text;

    #[derive(Clone)]
    struct FixedSectionBody {
        size: Bounds,
        builds: Arc<AtomicUsize>,
    }

    impl View for FixedSectionBody {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            self.builds.fetch_add(1, Ordering::SeqCst);
            self.clone()
        }
    }

    impl Widget for FixedSectionBody {
        type V = Self;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            self.size = view.size;
            Dirty::empty()
        }

        fn measure(
            &self,
            _: Constraints,
            _: MeasureChildren<'_, ()>,
            _: &mut Context<'_>,
        ) -> Measured {
            Measured::exact(self.size)
        }

        fn layout(
            &mut self,
            _: Bounds,
            _: Children<'_, ()>,
            _: &mut Context<'_>,
        ) -> LayoutEffect {
            LayoutEffect::Unchanged
        }

        fn render(&self, _: Bounds, _: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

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

    fn key_event(
        device: &mut DeviceEventState,
        code: Code,
        logical: Key,
        state: ElementState,
    ) -> DeviceEvent {
        device
            .process(DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
                physical_key: code,
                logical_key: logical,
                text: None,
                location: Location::Standard,
                state,
                repeat: false,
                snapshot: KeyboardState::default(),
            })))
            .expect("key event")
    }

    #[test]
    fn accordion_single_mode_toggles_respects_collapsible_flag_and_keys_panels() {
        let emitted = Arc::new(Mutex::new(Vec::<Option<usize>>::new()));
        let builds_0 = Arc::new(AtomicUsize::new(0));
        let builds_1 = Arc::new(AtomicUsize::new(0));

        let make = |open: Option<usize>, collapsible: bool| {
            let emitted_c = Arc::clone(&emitted);
            Accordion::single(open)
                .collapsible(collapsible)
                .item(
                    "Section 1",
                    FixedSectionBody {
                        size: Bounds::xy(200.0, 50.0),
                        builds: Arc::clone(&builds_0),
                    },
                )
                .item(
                    "Section 2",
                    FixedSectionBody {
                        size: Bounds::xy(200.0, 50.0),
                        builds: Arc::clone(&builds_1),
                    },
                )
                .key(17)
                .label("faq-accordion")
                .on_change(move |v| emitted_c.lock().expect("lock").push(v))
        };

        let initial = make(None, true);
        assert_eq!(View::key(&initial), Some(17));
        assert_eq!(View::label(&initial), Some("faq-accordion"));
        assert!(format!("{initial:?}").contains("Accordion"));

        let (mut tree, mut services, env) = setup_tree(&initial, Bounds::xy(300.0, 260.0));
        assert_eq!(builds_0.load(Ordering::SeqCst), 0);
        let mut device = DeviceEventState::default();

        // Click header 0 -> Some(0).
        click_at(&mut device, &mut tree, [40.0, 16.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Pointer);
        assert_eq!(*emitted.lock().expect("lock"), vec![Some(0)]);

        // Sync open = Some(0) with collapsible(true) -> clicking header 0 emits None.
        tree.update(&make(Some(0), true), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(300.0, 260.0), env, &mut services);
        assert_eq!(builds_0.load(Ordering::SeqCst), 1);

        click_at(&mut device, &mut tree, [40.0, 16.0], env, &mut services);
        assert_eq!(*emitted.lock().expect("lock"), vec![Some(0), None]);

        // With collapsible(false), clicking open header 0 emits nothing, clicking header 1 emits Some(1).
        tree.update(&make(Some(0), false), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(300.0, 260.0), env, &mut services);

        click_at(&mut device, &mut tree, [40.0, 16.0], env, &mut services);
        assert_eq!(emitted.lock().expect("lock").len(), 2);

        // Header 0 (~38px) + content (50px + 12px pad) + 1px divider = ~101px; header 1 sits around y=115.
        click_at(&mut device, &mut tree, [40.0, 115.0], env, &mut services);
        assert_eq!(*emitted.lock().expect("lock"), vec![Some(0), None, Some(1)]);
    }

    #[test]
    fn accordion_multi_mode_and_keyboard_navigation_with_disabled_and_modifiers() {
        let emitted = Arc::new(Mutex::new(Vec::<Vec<usize>>::new()));

        let make = |open: Vec<usize>| {
            let emitted_c = Arc::clone(&emitted);
            Accordion::multi(open)
                .item("First", Text::new("Body 1"))
                .accordion_item(AccordionItem::new("Disabled", Text::new("Body 2")).disabled(true))
                .item("Third", Text::new("Body 3"))
                .on_change_multi(move |v| emitted_c.lock().expect("lock").push(v))
        };

        let item = AccordionItem::new("Demo", Text::new("Body")).disabled(true);
        assert_eq!(item.title, "Demo");
        assert!(item.disabled);
        assert!(format!("{item:?}").contains("AccordionItem"));

        let (mut tree, mut services, env) = setup_tree(&make(vec![0]), Bounds::xy(320.0, 260.0));
        let mut device = DeviceEventState::default();

        // Tab focuses accordion on first enabled header (0) and renders focus ring.
        let before = render::render(&mut tree, env, &mut services).expect("render");
        let tab = key_event(
            &mut device,
            Code::Tab,
            Key::Named(NamedKey::Tab),
            ElementState::Pressed(0),
        );
        let _ = input::input(&mut tree, &tab, env, &mut services);
        let after = render::render(&mut tree, env, &mut services).expect("render");
        assert!(after.phases[0].objects.len() > before.phases[0].objects.len());

        // ArrowDown skips disabled 1 -> focuses 2; Enter toggles 2 -> emits [0, 2].
        let down = key_event(
            &mut device,
            Code::ArrowDown,
            Key::Named(NamedKey::ArrowDown),
            ElementState::Pressed(0),
        );
        let eff_down = input::input(&mut tree, &down, env, &mut services);
        assert_eq!(eff_down.propagation, Propagation::Stop);

        let enter = key_event(
            &mut device,
            Code::Enter,
            Key::Named(NamedKey::Enter),
            ElementState::Pressed(0),
        );
        let _ = input::input(&mut tree, &enter, env, &mut services);
        assert_eq!(*emitted.lock().expect("lock"), vec![vec![0, 2]]);

        // Sync [0, 2], Home jumps to 0, Space toggles 0 off -> emits [2].
        tree.update(&make(vec![0, 2]), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let home = key_event(
            &mut device,
            Code::Home,
            Key::Named(NamedKey::Home),
            ElementState::Pressed(0),
        );
        let _ = input::input(&mut tree, &home, env, &mut services);
        let space_down = key_event(
            &mut device,
            Code::Space,
            Key::Character(" ".into()),
            ElementState::Pressed(0),
        );
        let _ = input::input(&mut tree, &space_down, env, &mut services);
        let space_up = key_event(
            &mut device,
            Code::Space,
            Key::Character(" ".into()),
            ElementState::Released(0),
        );
        let _ = input::input(&mut tree, &space_up, env, &mut services);
        assert_eq!(*emitted.lock().expect("lock"), vec![vec![0, 2], vec![2]]);

        // Alt+Home and Ctrl+ArrowDown must pass through without mutating state.
        let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            Modifiers::ALT,
        )));
        let alt_home = key_event(
            &mut device,
            Code::Home,
            Key::Named(NamedKey::Home),
            ElementState::Pressed(0),
        );
        assert_eq!(
            input::input(&mut tree, &alt_home, env, &mut services).propagation,
            Propagation::Continue
        );

        let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            Modifiers::CONTROL,
        )));
        let ctrl_down = key_event(
            &mut device,
            Code::ArrowDown,
            Key::Named(NamedKey::ArrowDown),
            ElementState::Pressed(0),
        );
        assert_eq!(
            input::input(&mut tree, &ctrl_down, env, &mut services).propagation,
            Propagation::Continue
        );
        assert_eq!(emitted.lock().expect("lock").len(), 2);
    }

    #[test]
    fn accordion_measures_natural_height_without_inflating_and_supports_palettes() {
        use crate::layout::{Empty, LayoutExt, column};
        use crate::metrics::CrossAlign;

        let dark = AccordionStyle::from_palette(&ControlPalette::dark());
        let light = AccordionStyle::from_palette(&ControlPalette::light());
        assert_eq!(AccordionStyle::default(), dark);
        assert_ne!(dark.background, light.background);
        assert_ne!(dark.divider_color, light.divider_color);

        let closed_obs = Arc::new(Mutex::new(None));
        let open_obs = Arc::new(Mutex::new(None));

        let page = column()
            .cross_align(CrossAlign::Stretch)
            .child(MeasureProbe {
                constraints: Constraints::from_max_bounds(Bounds::xy(340.0, 1000.0)),
                observed: Arc::clone(&closed_obs),
                child: Accordion::single(None)
                    .palette(&ControlPalette::light())
                    .item("One", Empty::new().sized_px(200.0, 80.0))
                    .item("Two", Empty::new().sized_px(200.0, 80.0)),
            })
            .child(MeasureProbe {
                constraints: Constraints::from_max_bounds(Bounds::xy(340.0, 1000.0)),
                observed: Arc::clone(&open_obs),
                child: Accordion::single(Some(0))
                    .item("One", Empty::new().sized_px(200.0, 80.0))
                    .item("Two", Empty::new().sized_px(200.0, 80.0)),
            });

        let (_tree, _services, _env) = setup_tree(&page, Bounds::xy(340.0, 1000.0));
        let cm = closed_obs.lock().expect("lock").expect("closed measured");
        let om = open_obs.lock().expect("lock").expect("open measured");

        // Closed: 2 headers + 1px divider (~75px << 1000px).
        assert!(cm.preferred.y > 40.0 && cm.preferred.y < 120.0);
        // Open: closed height + 80px content + 12px bottom padding.
        assert!((om.preferred.y - (cm.preferred.y + 92.0)).abs() < 1.0);
    }

    fn scene_textures(scene: &render_interface::Scene) -> Vec<render_interface::TextureId> {
        scene
            .phases
            .iter()
            .flat_map(|p| p.objects.iter().map(|o| o.texture))
            .collect()
    }

    #[test]
    fn accordion_inherits_provided_palette_switches_live_and_respects_explicit_override() {
        let bounds = Bounds::xy(340.0, 220.0);
        let env = FrameEnv::default();
        let mut services = Services::new();
        let dark = ControlPalette::dark();
        let light = ControlPalette::light();
        let probe = ControlPalette {
            border: Color::TRANSPARENT,
            text_muted: Color::TRANSPARENT,
            ..light
        };

        let make_inherited = |palette: ControlPalette| {
            Provide::new(
                palette,
                Accordion::single(Some(0))
                    .item("Section A", crate::layout::Empty::new())
                    .item("Section B", crate::layout::Empty::new()),
            )
        };

        let mut tree = Tree::new();
        tree.update(&make_inherited(dark), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let dark_tex = scene_textures(&render::render(&mut tree, env, &mut services).expect("dark"));
        assert!(!dark_tex.is_empty());

        // Equal Provide preserves cached textures.
        tree.update(&make_inherited(dark), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        assert_eq!(
            dark_tex,
            scene_textures(&render::render(&mut tree, env, &mut services).expect("dark eq"))
        );

        // Live switch Dark -> Light invalidates and re-renders surface, dividers, chevrons, titles.
        tree.update(&make_inherited(light), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let light_tex =
            scene_textures(&render::render(&mut tree, env, &mut services).expect("light"));
        assert_eq!(light_tex.len(), dark_tex.len());
        assert_ne!(light_tex, dark_tex);

        // Probe with transparent border/divider + chevrons drops 4 objects (1 border + 1 divider + 2 chevrons).
        tree.update(&make_inherited(probe), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let probe_tex =
            scene_textures(&render::render(&mut tree, env, &mut services).expect("probe"));
        assert_eq!(probe_tex.len() + 4, dark_tex.len());

        // Explicit .style(...) override ignores enclosing Provide(probe) and keeps cached textures.
        let explicit_style = AccordionStyle::from_palette(&dark);
        let make_explicit = |outer: ControlPalette| {
            Provide::new(
                outer,
                Accordion::single(Some(0))
                    .style(explicit_style.clone())
                    .item("Section A", crate::layout::Empty::new())
                    .item("Section B", crate::layout::Empty::new()),
            )
        };
        let mut explicit_tree = Tree::new();
        explicit_tree.update(&make_explicit(probe), env, &mut services);
        let _ = poll::poll(&mut explicit_tree, env, &mut services);
        layout::layout(&mut explicit_tree, bounds, env, &mut services);
        let tex1 =
            scene_textures(&render::render(&mut explicit_tree, env, &mut services).expect("exp 1"));
        assert_eq!(tex1.len(), dark_tex.len());

        explicit_tree.update(&make_explicit(light), env, &mut services);
        let _ = poll::poll(&mut explicit_tree, env, &mut services);
        layout::layout(&mut explicit_tree, bounds, env, &mut services);
        let tex2 =
            scene_textures(&render::render(&mut explicit_tree, env, &mut services).expect("exp 2"));
        assert_eq!(tex1, tex2);
    }
}
