//! Segmented pill selection control ([`SegmentedControl`], [`SegmentOption`], and
//! [`SegmentedControlStyle`]).
//!
//! `SegmentedControl` arranges equal-width mutually exclusive segments inside a single
//! rounded track pill with an elevated/accent active segment pill, per-segment hover tint,
//! and Active Descendant keyboard navigation (`ArrowLeft`, `ArrowRight`, `Home`, `End`,
//! `Space`, `Enter`) skipping disabled segments.

use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, InputEffect, InputPolicy, LayoutEffect,
    MeasureChildren, MouseRay, PollEffect, TreeContext, View, Widget, WidgetEvent, WidgetInput,
    WidgetRender, WidgetState,
};
use nalgebra::{Matrix4, Vector3};

use crate::function::SharedCallback;
use crate::metrics::{EdgeInsets, sanitize_bounds, sanitize_measured, sanitize_non_negative};
use crate::model::resources::has_positive_xy;
use crate::model::text::TextContent;
use crate::model::{
    Color, CornerRadius, FontWeight, PaintSink, ShapeStyle, TextAlign, TextStyle,
    TextVisual, TextWrap, Visual,
};

use super::choice::{ChoiceItem, ChoiceKind, ChoiceState, ItemRect, Selection};
use super::style::LabelFontVersion;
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
    Explicit(Arc<SegmentedControlStyle>),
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
#[derive(Clone)]
pub struct SegmentedControl {
    labels: Vec<SegmentLabel>,
    selected: usize,
    disabled: bool,
    appearance: SegmentedControlAppearance,
    on_change: Option<SharedCallback<usize>>,
    key: Option<u64>,
    label: Option<String>,
}

impl SegmentedControl {
    /// Creates a `SegmentedControl` with `options` and the currently `selected` index.
    #[must_use]
    pub fn new(options: impl Into<Vec<SegmentOption>>, selected: usize) -> Self {
        Self {
            labels: options
                .into()
                .into_iter()
                .enumerate()
                .map(|(index, option)| SegmentLabel {
                    option,
                    group_disabled: false,
                    active: index == selected,
                    appearance: SegmentedControlAppearance::Inherited,
                })
                .collect(),
            selected,
            disabled: false,
            appearance: SegmentedControlAppearance::Inherited,
            on_change: None,
            key: None,
            label: None,
        }
    }

    /// Disables pointer and keyboard interaction for the entire control.
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        for label in &mut self.labels {
            label.group_disabled = disabled;
        }
        self
    }

    /// Replaces the [`SegmentedControlStyle`].
    #[must_use]
    pub fn style(mut self, style: SegmentedControlStyle) -> Self {
        self.appearance = SegmentedControlAppearance::Explicit(Arc::new(style));
        for label in &mut self.labels {
            label.appearance = self.appearance.clone();
        }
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
            .field("segment_count", &self.labels.len())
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
    type W = SegmentedControlWidget;
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let items: Vec<_> = self
            .labels
            .iter()
            .map(|label| ChoiceItem {
                disabled: label.option.disabled,
                data: (),
            })
            .collect();
        let selection = Selection::Single {
            selected: Some(self.selected),
            on_select: self.on_change.clone(),
        };
        let (widget, dirty) = if let Some(mut widget) = widget {
            let prev_layout = widget.appearance.layout_style();
            let next_layout = self.appearance.layout_style();
            let layout_changed = widget.choice.items().len() != items.len()
                || sanitize_non_negative(prev_layout.padding)
                    != sanitize_non_negative(next_layout.padding)
                || prev_layout.segment_padding != next_layout.segment_padding;
            let redraw = widget.choice.update(items, selection, self.disabled);
            let dirty = if layout_changed {
                Dirty::LAYOUT | Dirty::RENDER
            } else if redraw || widget.appearance != self.appearance {
                Dirty::RENDER
            } else {
                Dirty::empty()
            };

            widget.appearance = self.appearance.clone();
            (widget, dirty)
        } else {
            (
                Box::new(SegmentedControlWidget {
                    choice: ChoiceState::new(items, selection, self.disabled),

                    appearance: self.appearance.clone(),
                    segment_rects: Vec::new(),
                }),
                Dirty::empty(),
            )
        };
        ctx.children(|children| {
            for label in &self.labels {
                children.child(label);
            }
        });
        (widget, dirty)
    }
}

#[derive(Debug, Clone, PartialEq)]
struct SegmentLabel {
    option: SegmentOption,
    group_disabled: bool,
    active: bool,
    appearance: SegmentedControlAppearance,
}

impl SegmentLabel {
    fn disabled(&self) -> bool {
        self.group_disabled || self.option.disabled
    }
}

impl View for SegmentLabel {
    type W = SegmentLabelWidget;
    type ChildData = ();

    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        mut ctx: TreeContext<'_>,
    ) -> (Box<Self::W>, Dirty) {
        if let Some(mut widget) = widget {
            let font_changed = widget.font_version.changed(&ctx.context());
            let text_changed = widget.text != self.option.label;
            let layout_style_changed = widget.appearance.layout_style().text_style
                != self.appearance.layout_style().text_style;
            let visual_changed = widget.appearance != self.appearance
                || widget.disabled != self.disabled()
                || widget.active != self.active;
            widget.text.clone_from(&self.option.label);
            widget.disabled = self.disabled();
            widget.active = self.active;
            widget.appearance = self.appearance.clone();

            let dirty = if font_changed || text_changed || layout_style_changed {
                Dirty::LAYOUT | Dirty::RENDER
            } else if visual_changed {
                Dirty::RENDER
            } else {
                Dirty::empty()
            };
            (widget, dirty)
        } else {
            let font_version = LabelFontVersion::new(&ctx.context());
            (
                Box::new(SegmentLabelWidget {
                    text: self.option.label.clone(),
                    disabled: self.disabled(),
                    active: self.active,
                    appearance: self.appearance.clone(),
                    font_version,
                }),
                Dirty::empty(),
            )
        }
    }
}

struct SegmentLabelWidget {
    text: String,
    disabled: bool,
    active: bool,
    appearance: SegmentedControlAppearance,
    font_version: LabelFontVersion,
}

impl Widget for SegmentLabelWidget {
    type V = SegmentLabel;

    fn poll(&mut self, state: WidgetState, mut pass: TreeContext<'_>) -> PollEffect {
        self.font_version.poll(state, &pass.context())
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
        let engine = self.font_version.for_measure(ctx);
        let style = self.appearance.layout_style();
        let content = TextContent::Plain(self.text.clone());
        let mut shaped = engine.shape_content(&content, &style.text_style, TextWrap::NoWrap);
        shaped.break_lines(None, TextAlign::Center, None);
        let [w, h] = shaped.size();
        Measured::exact(sanitize_bounds(Bounds::xy(w, h)))
    }
}

impl WidgetInput for SegmentLabelWidget {}

impl WidgetRender for SegmentLabelWidget {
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

pub struct SegmentedControlWidget {
    choice: ChoiceState,

    appearance: SegmentedControlAppearance,
    segment_rects: Vec<ItemRect>,
}

impl SegmentedControlWidget {
    #[inline]
    #[must_use]
    fn track_padding(&self) -> f32 {
        sanitize_non_negative(self.appearance.layout_style().padding)
    }
}

impl Widget for SegmentedControlWidget {
    type V = SegmentedControl;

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

                next_rects.push(ItemRect {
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
}

impl WidgetInput for SegmentedControlWidget {
    fn input(
        &mut self,
        _bounds: Bounds,
        event: &DeviceEvent,
        _ctx: &mut Context<'_>,
    ) -> InputEffect {
        self.choice.input(ChoiceKind::Segments, event, |pos| {
            self.segment_rects
                .iter()
                .position(|rect| rect.contains(pos))
        })
    }

    fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
        self.choice.notify(event)
    }

    fn input_policy(&self) -> InputPolicy {
        self.choice.input_policy()
    }

    fn cursor(&self, _bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> Option<CursorIcon> {
        self.choice.cursor(ray, |pos| {
            self.segment_rects
                .iter()
                .position(|rect| rect.contains(pos))
        })
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> bool {
        has_positive_xy(bounds)
            && bounds.z >= 0.0
            && ray.intersect_xy().is_some_and(|[x, y]| {
                (0.0..=bounds.x).contains(&x) && (0.0..=bounds.y).contains(&y)
            })
    }
}

impl WidgetRender for SegmentedControlWidget {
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

        let focus_visible = self.choice.focus_visible();
        let active_cursor = self.choice.active();

        // 2. Per-segment hover tint, active pill fill, and focus-visible ring.
        for (i, rect) in self.segment_rects.iter().enumerate() {
            if rect.w <= 0.0 || rect.h <= 0.0 {
                continue;
            }
            let is_disabled = !self.choice.enabled(i);
            let is_selected = self.choice.selected(i);
            let is_hovered = !is_disabled && self.choice.hovered(i);
            let is_pressed = !is_disabled && self.choice.pressed(i, active_cursor);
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
    use matcha_better_tree::widget::Propagation;
    use std::sync::Mutex;

    use matcha_better_tree::StandaloneUi;
    use matcha_better_tree::env::FrameEnv;
    use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
    use matcha_window::event::device_event::{
        Code, DeviceEventData, DeviceEventState, ElementState, Key, KeyInput, KeyboardState,
        Location, Modifiers, MouseInput, NamedKey,
    };

    use crate::function::KeyArea;

    fn setup_ui<V: View>(view: &V, bounds: Bounds) -> (StandaloneUi, FrameEnv) {
        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        ui.update(view, env);
        let _ = ui.poll(env);
        ui.layout(bounds, env);
        let _ = ui.sync_input_state(env);
        (ui, env)
    }

    fn move_mouse(
        device: &mut DeviceEventState,
        ui: &mut StandaloneUi,
        pos: [f32; 2],
        env: FrameEnv,
    ) {
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position: pos }),
            }))
            .expect("move");
        let _ = ui.input(&ev, env);
    }

    fn click_at(
        device: &mut DeviceEventState,
        ui: &mut StandaloneUi,
        pos: [f32; 2],
        env: FrameEnv,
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
            let _ = ui.input(&ev, env);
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
    fn segmented_control_navigation_before_the_parent_updates_selection() {
        let changes = Arc::new(Mutex::new(Vec::new()));
        let log = changes.clone();
        let view = SegmentedControl::new(vec![SegmentOption::new("A"), SegmentOption::new("B")], 0)
            .on_change(move |i| log.lock().expect("lock").push(i));
        let (mut ui, env) = setup_ui(&view, Bounds::xy(240.0, 120.0));

        for key in [
            NamedKey::Tab,
            NamedKey::ArrowDown,
            NamedKey::ArrowLeft,
            NamedKey::ArrowRight,
        ] {
            let event = key_event(
                Key::Named(key),
                ElementState::Pressed(1),
                Modifiers::empty(),
            );
            let _ = ui.input(&event, env);
        }
        assert_eq!(*changes.lock().expect("lock"), vec![1, 0]);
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

        let muted = control.clone().disabled(true).palette(&ControlPalette::light());
        assert!(muted.labels.iter().all(|label| label.disabled()));
        assert!(muted.labels.iter().all(|label| label.appearance == muted.appearance));
        let restored = muted.disabled(false);
        assert!(!restored.labels[0].disabled());
        assert!(restored.labels[1].disabled());
        assert!(!control.labels[0].disabled());

        // Width 306 -> pad 3 on each side -> inner 300 -> 3 equal 100px segments:
        // [3..103], [103..203], [203..303].
        let (mut ui, env) = setup_ui(&control, Bounds::xy(306.0, 36.0));
        let mut device = DeviceEventState::default();

        // Hover over disabled middle segment -> Default cursor.
        move_mouse(&mut device, &mut ui, [150.0, 18.0], env);
        assert_eq!(ui.cursor_icon(), CursorIcon::Default);

        // Clicking disabled middle segment emits nothing.
        click_at(&mut device, &mut ui, [150.0, 18.0], env);
        assert!(emitted.lock().expect("lock").is_empty());

        // Hover over enabled right segment -> Pointer cursor; clicking emits 2.
        move_mouse(&mut device, &mut ui, [250.0, 18.0], env);
        assert_eq!(ui.cursor_icon(), CursorIcon::Pointer);
        click_at(&mut device, &mut ui, [250.0, 18.0], env);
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

        let (mut ui, env) = setup_ui(&make(0), Bounds::xy(320.0, 36.0));

        // Tab focuses the control.
        let tab = key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(1), Modifiers::empty());
        let _ = ui.input(&tab, env);

        // ArrowRight from 0 skips disabled 1 -> 2; End -> 3; ArrowRight wraps -> 0; ArrowLeft wraps -> 3; Home -> 0.
        for (key, expected) in [
            (NamedKey::ArrowRight, 2),
            (NamedKey::End, 3),
            (NamedKey::ArrowRight, 0),
            (NamedKey::ArrowLeft, 3),
            (NamedKey::Home, 0),
        ] {
            let ev = key_event(Key::Named(key), ElementState::Pressed(1), Modifiers::empty());
            let _ = ui.input(&ev, env);
            ui.update(&make(expected), env);
            let _ = ui.poll(env);
        }
        assert_eq!(*emitted.lock().expect("lock"), vec![2, 3, 0, 3, 0]);

        // Alt+Home and Ctrl+ArrowRight must pass through to parent KeyArea.
        bubbled.lock().expect("lock").clear();
        let alt_home = key_event(
            Key::Named(NamedKey::Home),
            ElementState::Pressed(1),
            Modifiers::ALT,
        );
        let _ = ui.input(&alt_home, env);
        let ctrl_right = key_event(
            Key::Named(NamedKey::ArrowRight),
            ElementState::Pressed(1),
            Modifiers::CONTROL,
        );
        let _ = ui.input(&ctrl_right, env);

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
        let (mut ui, env) = setup_ui(&control, Bounds::xy(200.0, 36.0));
        let scene = ui.render(env).expect("render");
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
        ui.update(&disabled, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(200.0, 36.0), env);
        let mut device = DeviceEventState::default();
        click_at(&mut device, &mut ui, [150.0, 18.0], env);
        assert!(emitted.lock().expect("lock").is_empty());
    }

    #[test]
    fn segmented_control_inherits_provided_control_palette_and_respects_explicit_override() {
        use std::path::Path;

        use matcha_better_tree::provide::Provide;

        use crate::model::{GenericFamily, TextEngine};

        let setup_with_font = |view: &Provide<ControlPalette, SegmentedControl>| {
            let env = FrameEnv::default();
            let mut ui = StandaloneUi::new();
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
            ui.resources_mut().insert_resource(engine);
            ui.update(view, env);
            let _ = ui.poll(env);
            ui.layout(Bounds::xy(200.0, 36.0), env);
            (ui, env)
        };

        let dark = ControlPalette::dark();
        let light = ControlPalette::light();

        let make_inherited = || {
            SegmentedControl::new(
                vec![SegmentOption::new("Day"), SegmentOption::new("Month")],
                0,
            )
        };
        let (mut ui, env) = setup_with_font(&Provide::new(dark, make_inherited()));
        let dark_textures: Vec<_> = ui.render(env).expect("dark").phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        // Track (fill+border) + active pill (fill+border) + 2 segment labels = 6 objects.
        assert_eq!(dark_textures.len(), 6);

        ui.update(&Provide::new(light, make_inherited()), env);
        let _ = ui.poll(env);
        let light_textures: Vec<_> = ui.render(env).expect("light").phases[0]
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
        let (mut ov_ui, ov_env) = setup_with_font(&Provide::new(light, make_explicit()));
        let ov_1: Vec<_> = ov_ui.render(ov_env).expect("ov1").phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        ov_ui.update(&Provide::new(dark, make_explicit()), ov_env);
        let _ = ov_ui.poll(ov_env);
        let ov_2: Vec<_> = ov_ui.render(ov_env).expect("ov2").phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        assert_eq!(ov_1, ov_2, "explicit .palette() must override Provide");
    }
}
