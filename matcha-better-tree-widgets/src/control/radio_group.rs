//! Radio button group selection control ([`RadioGroup`], [`RadioOption`], and [`RadioGroupStyle`]).
//!
//! `RadioGroup` renders a vertical or horizontal list of mutually exclusive radio indicators
//! paired with text labels. It implements the Active Descendant keyboard model: the group
//! itself is a single [`matcha_better_tree::widget::FocusPolicy::TabStop`] (while enabled with at least one enabled option),
//! navigating across enabled options with arrow keys, `Home`, and `End`, and activating via
//! `Space`, `Enter`, or pointer click.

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
use crate::metrics::{
    Axis, sanitize_limit, sanitize_measured, sanitize_non_negative, sanitize_range,
};
use crate::model::resources::has_positive_xy;
use crate::model::text::TextContent;
use crate::model::{
    Color, PaintSink, ShapeStyle, TextAlign, TextStyle, TextVisual, TextWrap, Visual,
};

use super::choice::{ChoiceItem, ChoiceKind, ChoiceState, ItemRect, Selection};
use super::style::LabelFontVersion;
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
    Explicit(Arc<RadioGroupStyle>),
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
#[derive(Clone)]
pub struct RadioGroup {
    labels: Vec<RadioLabel>,
    selected: Option<usize>,
    axis: Axis,
    disabled: bool,
    appearance: RadioGroupAppearance,
    on_change: Option<SharedCallback<usize>>,
    key: Option<u64>,
    label: Option<String>,
}

impl RadioGroup {
    /// Creates a `RadioGroup` with `options` and the currently `selected` option index.
    #[must_use]
    pub fn new(options: impl Into<Vec<RadioOption>>, selected: Option<usize>) -> Self {
        Self {
            labels: options
                .into()
                .into_iter()
                .map(|option| RadioLabel {
                    option,
                    group_disabled: false,
                    appearance: RadioGroupAppearance::Inherited,
                })
                .collect(),
            selected,
            axis: Axis::Vertical,
            disabled: false,
            appearance: RadioGroupAppearance::Inherited,
            on_change: None,
            key: None,
            label: None,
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
        self.disabled = disabled;
        for label in &mut self.labels {
            label.group_disabled = disabled;
        }
        self
    }

    /// Replaces the [`RadioGroupStyle`].
    #[must_use]
    pub fn style(mut self, style: RadioGroupStyle) -> Self {
        self.appearance = RadioGroupAppearance::Explicit(Arc::new(style));
        for label in &mut self.labels {
            label.appearance = self.appearance.clone();
        }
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
            .field("option_count", &self.labels.len())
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
    type W = RadioGroupWidget;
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
            selected: self.selected,
            on_select: self.on_change.clone(),
        };
        let (widget, dirty) = if let Some(mut widget) = widget {
            let prev_layout = widget.appearance.layout_style();
            let next_layout = self.appearance.layout_style();
            let layout_changed = widget.axis != self.axis
                || widget.choice.items().len() != items.len()
                || sanitize_non_negative(prev_layout.indicator_size)
                    != sanitize_non_negative(next_layout.indicator_size)
                || sanitize_non_negative(prev_layout.item_gap)
                    != sanitize_non_negative(next_layout.item_gap)
                || sanitize_non_negative(prev_layout.label_gap)
                    != sanitize_non_negative(next_layout.label_gap);
            let redraw = widget.choice.update(items, selection, self.disabled);
            let dirty = if layout_changed {
                Dirty::LAYOUT | Dirty::RENDER
            } else if redraw || widget.appearance != self.appearance {
                Dirty::RENDER
            } else {
                Dirty::empty()
            };
            widget.axis = self.axis;
            widget.appearance = self.appearance.clone();
            (widget, dirty)
        } else {
            (
                Box::new(RadioGroupWidget {
                    choice: ChoiceState::new(items, selection, self.disabled),
                    axis: self.axis,
                    appearance: self.appearance.clone(),
                    item_layouts: Vec::new(),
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
struct RadioLabel {
    option: RadioOption,
    group_disabled: bool,
    appearance: RadioGroupAppearance,
}

impl RadioLabel {
    fn disabled(&self) -> bool {
        self.group_disabled || self.option.disabled
    }
}

impl View for RadioLabel {
    type W = RadioLabelWidget;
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
            let visual_changed =
                widget.appearance != self.appearance || widget.disabled != self.disabled();
            widget.text.clone_from(&self.option.label);
            widget.disabled = self.disabled();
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
                Box::new(RadioLabelWidget {
                    text: self.option.label.clone(),
                    disabled: self.disabled(),
                    appearance: self.appearance.clone(),
                    font_version,
                }),
                Dirty::empty(),
            )
        }
    }
}

struct RadioLabelWidget {
    text: String,
    disabled: bool,
    appearance: RadioGroupAppearance,
    font_version: LabelFontVersion,
}

impl Widget for RadioLabelWidget {
    type V = RadioLabel;

    fn poll(&mut self, state: WidgetState, mut pass: TreeContext<'_>) -> PollEffect {
        self.font_version.poll(state, &pass.context())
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
        let engine = self.font_version.for_measure(ctx);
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
}

impl WidgetInput for RadioLabelWidget {}

impl WidgetRender for RadioLabelWidget {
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
struct RadioItemLayout {
    hit_rect: ItemRect,
    indicator_origin: [f32; 2],
}

pub struct RadioGroupWidget {
    choice: ChoiceState,
    axis: Axis,
    appearance: RadioGroupAppearance,
    item_layouts: Vec<RadioItemLayout>,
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
}

impl Widget for RadioGroupWidget {
    type V = RadioGroup;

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
}

impl WidgetInput for RadioGroupWidget {
    fn input(
        &mut self,
        _bounds: Bounds,
        event: &DeviceEvent,
        _ctx: &mut Context<'_>,
    ) -> InputEffect {
        self.choice.input(ChoiceKind::Radio, event, |pos| {
            self.item_layouts
                .iter()
                .position(|rect| rect.hit_rect.contains(pos))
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
            self.item_layouts
                .iter()
                .position(|rect| rect.hit_rect.contains(pos))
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

impl WidgetRender for RadioGroupWidget {
    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        let style = self.appearance.resolve(ctx);
        let indicator = sanitize_non_negative(style.indicator_size);
        if !has_positive_xy(bounds) || indicator <= 0.0 || self.item_layouts.is_empty() {
            return draw;
        }

        let dot = sanitize_non_negative(style.dot_size).min(indicator);
        let focus_visible = self.choice.focus_visible();
        let active = self.choice.active();

        for (i, item) in self.item_layouts.iter().enumerate() {
            let is_disabled = !self.choice.enabled(i);
            let is_selected = self.choice.selected(i);
            let is_hovered = !is_disabled && self.choice.hovered(i);
            let is_pressed = !is_disabled && self.choice.pressed(i, active);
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
    fn radio_group_navigation_before_the_parent_updates_selection() {
        let changes = Arc::new(Mutex::new(Vec::new()));
        let log = changes.clone();
        let view = RadioGroup::new(vec![RadioOption::new("A"), RadioOption::new("B")], Some(0))
            .on_change(move |i| log.lock().expect("lock").push(i));
        let (mut ui, env) = setup_ui(&view, Bounds::xy(240.0, 120.0));

        for key in [NamedKey::Tab, NamedKey::ArrowLeft, NamedKey::ArrowDown] {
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

        let muted = group.clone().disabled(true).palette(&ControlPalette::light());
        assert!(muted.labels.iter().all(|label| label.disabled()));
        assert!(muted.labels.iter().all(|label| label.appearance == muted.appearance));
        let restored = muted.disabled(false);
        assert!(!restored.labels[0].disabled());
        assert!(restored.labels[1].disabled());
        assert!(!group.labels[0].disabled());

        let (mut ui, env) = setup_ui(&group, Bounds::xy(200.0, 120.0));
        let mut device = DeviceEventState::default();

        // Hover over option 0 -> Pointer cursor.
        move_mouse(&mut device, &mut ui, [20.0, 9.0], env);
        assert_eq!(ui.cursor_icon(), CursorIcon::Pointer);

        // Hover over disabled option 1 (around y = 28..46) -> Default cursor.
        move_mouse(&mut device, &mut ui, [20.0, 36.0], env);
        assert_eq!(ui.cursor_icon(), CursorIcon::Default);

        // Clicking disabled option 1 emits nothing.
        click_at(&mut device, &mut ui, [20.0, 36.0], env);
        assert!(emitted.lock().expect("lock").is_empty());

        // Clicking enabled option 2 (around y = 56..74) emits 2.
        click_at(&mut device, &mut ui, [20.0, 64.0], env);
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

        let (mut ui, env) = setup_ui(&make(Some(0)), Bounds::xy(200.0, 140.0));

        // Tab focuses the RadioGroup as a single TabStop.
        let tab = key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(1), Modifiers::empty());
        let _ = ui.input(&tab, env);

        // ArrowDown from 0 skips disabled 1 -> selects 2.
        let down = key_event(
            Key::Named(NamedKey::ArrowDown),
            ElementState::Pressed(1),
            Modifiers::empty(),
        );
        let _ = ui.input(&down, env);
        assert_eq!(*emitted.lock().expect("lock"), vec![2]);

        ui.update(&make(Some(2)), env);
        let _ = ui.poll(env);

        // End -> 3; then ArrowRight wraps to 0; then ArrowUp wraps back to 3; Home -> 0.
        for (key, expected) in [
            (NamedKey::End, 3),
            (NamedKey::ArrowRight, 0),
            (NamedKey::ArrowUp, 3),
            (NamedKey::Home, 0),
        ] {
            let ev = key_event(Key::Named(key), ElementState::Pressed(1), Modifiers::empty());
            let _ = ui.input(&ev, env);
            ui.update(&make(Some(expected)), env);
            let _ = ui.poll(env);
        }
        assert_eq!(*emitted.lock().expect("lock"), vec![2, 3, 0, 3, 0]);

        // Modifier shortcuts (Alt+Home, Ctrl+ArrowDown) MUST pass through to parent KeyArea!
        bubbled.lock().expect("lock").clear();
        let alt_home = key_event(
            Key::Named(NamedKey::Home),
            ElementState::Pressed(1),
            Modifiers::ALT,
        );
        let _ = ui.input(&alt_home, env);
        let ctrl_down = key_event(
            Key::Named(NamedKey::ArrowDown),
            ElementState::Pressed(1),
            Modifiers::CONTROL,
        );
        let _ = ui.input(&ctrl_down, env);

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

        let (mut ui, env) = setup_ui(&group, Bounds::xy(240.0, 40.0));
        let scene = ui.render(env).expect("render");
        // Two radio circles (fill+border each) + 1 inner dot + 2 text labels > 0 objects.
        assert!(scene.phases[0].objects.len() >= 5);

        // Disabled group ignores clicks and produces valid render.
        let emitted = Arc::new(Mutex::new(Vec::new()));
        let emitted_c = Arc::clone(&emitted);
        let disabled = RadioGroup::new(vec![RadioOption::new("A"), RadioOption::new("B")], None)
            .disabled(true)
            .on_change(move |i| emitted_c.lock().expect("lock").push(i));
        ui.update(&disabled, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(200.0, 80.0), env);
        let mut device = DeviceEventState::default();
        click_at(&mut device, &mut ui, [12.0, 10.0], env);
        assert!(emitted.lock().expect("lock").is_empty());
    }

    #[test]
    fn radio_group_inherits_provided_control_palette_and_respects_explicit_override() {
        use std::path::Path;

        use matcha_better_tree::provide::Provide;

        use crate::model::{GenericFamily, TextEngine};

        let setup_with_font = |view: &Provide<ControlPalette, RadioGroup>| {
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
            ui.layout(Bounds::xy(200.0, 80.0), env);
            (ui, env)
        };

        let dark = ControlPalette::dark();
        let light = ControlPalette::light();

        let make_inherited = || {
            RadioGroup::new(
                vec![RadioOption::new("Small"), RadioOption::new("Large")],
                Some(0),
            )
        };
        let (mut ui, env) = setup_with_font(&Provide::new(dark, make_inherited()));
        let dark_textures: Vec<_> = ui.render(env).expect("dark").phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        // 2 circles (fill+border) + 1 dot + 2 text labels = 7 objects.
        assert_eq!(dark_textures.len(), 7);

        ui.update(&Provide::new(light, make_inherited()), env);
        let _ = ui.poll(env);
        let light_textures: Vec<_> = ui.render(env).expect("light").phases[0]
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
