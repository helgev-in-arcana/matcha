//! Non-virtual single- and multi-select list box control ([`ListBox`], [`ListBoxItem`], and
//! [`ListBoxStyle`]).
//!
//! `ListBox` renders a vertical list of selectable rows (each with a primary label and optional
//! secondary caption) inside a styled container designed to work standalone or inside a
//! [`ScrollArea`](super::ScrollArea). Selection mode is enforced internally via a single
//! `Selection` state enum so single-select ([`ListBox::single`]) and multi-select
//! ([`ListBox::multi`]) states and callbacks can never conflict.

use std::fmt;
use std::sync::Arc;

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, InputEffect, InputPolicy, LayoutEffect,
    MeasureChildren, MouseRay, TreeContext, View, Widget, WidgetEvent, WidgetInput, WidgetRender,
};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{
    EdgeInsets, sanitize_limit, sanitize_measured, sanitize_non_negative, sanitize_range,
};
use crate::model::resources::has_positive_xy;
use crate::model::text::TextContent;
use crate::model::{
    Color, CornerRadius, PaintSink, ShapeStyle, TextAlign, TextEngine, TextStyle, TextVisual,
    TextWrap, Visual,
};

use super::choice::{ChoiceItem, ChoiceKind, ChoiceState, ItemRect, Selection};
use super::style::{
    ControlPalette, FOCUS_RING_WIDTH, caption_text_style, control_text_style, paint_visual_at,
    resolve_axis_fit,
};

const SECONDARY_LINE_GAP: f32 = 2.0;

/// Single selectable row inside a [`ListBox`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListBoxItem {
    /// Primary row text.
    pub label: String,
    /// Optional secondary description rendered beneath [`Self::label`].
    pub secondary: Option<String>,
    /// Disables pointer and keyboard selection for this individual row.
    pub disabled: bool,
}

impl ListBoxItem {
    /// Creates an enabled [`ListBoxItem`] with `label` and no secondary text.
    #[must_use]
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            secondary: None,
            disabled: false,
        }
    }

    /// Attaches an optional secondary description line below the primary label.
    #[must_use]
    pub fn secondary(mut self, secondary: impl Into<String>) -> Self {
        self.secondary = Some(secondary.into());
        self
    }

    /// Sets whether this row is individually disabled.
    #[must_use]
    pub const fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }
}

/// Complete visual and spacing styling descriptor for [`ListBox`].
#[derive(Debug, Clone, PartialEq)]
pub struct ListBoxStyle {
    /// Outer container surface fill color.
    pub background: Color,
    /// Outer container border width in logical pixels (default `1.0`).
    pub border_width: f32,
    /// Outer container border color.
    pub border_color: Color,
    /// Outer container corner radii (default `8.0` uniform).
    pub radius: CornerRadius,
    /// Inner container padding surrounding all rows (default `4.0` uniform).
    pub padding: EdgeInsets,
    /// Inner padding inside each row (default `10.0` horizontal, `8.0` vertical).
    pub row_padding: EdgeInsets,
    /// Corner radii of each highlighted/selected row (default `6.0` uniform).
    pub row_radius: CornerRadius,
    /// Vertical spacing between adjacent rows in logical pixels (default `2.0`).
    pub row_gap: f32,
    /// Background tint for hovered unselected enabled rows.
    pub row_hover_bg: Color,
    /// Background fill for selected rows at rest.
    pub row_selected_bg: Color,
    /// Background fill for selected rows while hovered.
    pub row_selected_hover_bg: Color,
    /// Keyboard active-descendant focus ring color drawn around the active row.
    pub active_ring_color: Color,
    /// Primary label typography for enabled unselected rows.
    pub text_style: TextStyle,
    /// Primary label foreground color for enabled selected rows.
    pub selected_text_color: Color,
    /// Secondary caption typography for enabled unselected rows.
    pub secondary_style: TextStyle,
    /// Foreground color for disabled row labels and secondary captions.
    pub disabled_text_color: Color,
}

impl ListBoxStyle {
    /// Derives a [`ListBoxStyle`] from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            background: palette.surface_subtle,
            border_width: 1.0,
            border_color: palette.border,
            radius: CornerRadius::all(8.0),
            padding: EdgeInsets::all(4.0),
            row_padding: EdgeInsets::symmetric(10.0, 8.0),
            row_radius: CornerRadius::all(6.0),
            row_gap: 2.0,
            row_hover_bg: palette.surface_hover,
            row_selected_bg: palette.accent,
            row_selected_hover_bg: palette.accent_hover,
            active_ring_color: palette.focus_ring,
            text_style: control_text_style(palette.text),
            selected_text_color: palette.text_on_accent,
            secondary_style: caption_text_style(palette.text_muted),
            disabled_text_color: palette.disabled_fg,
        }
    }
}

impl Default for ListBoxStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::dark())
    }
}


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ListBoxTextRole {
    secondary: bool,
    disabled: bool,
    selected: bool,
}

#[derive(Debug, Clone, PartialEq)]
enum ListBoxTextStyle {
    Inherited(ListBoxTextRole),
    Explicit(TextStyle),
}

impl ListBoxTextStyle {
    #[must_use]
    fn layout_style(&self) -> TextStyle {
        match self {
            Self::Inherited(role) => {
                if role.secondary {
                    caption_text_style(Color::WHITE)
                } else {
                    control_text_style(Color::WHITE)
                }
            }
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
                let style = ListBoxStyle::from_palette(&palette);
                if role.secondary {
                    resolve_secondary_style(&style, role.disabled, role.selected)
                } else {
                    resolve_primary_style(&style, role.disabled, role.selected)
                }
            }
            Self::Explicit(style) => style.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct ListBoxText {
    content: String,
    style: ListBoxTextStyle,
}

impl View for ListBoxText {
    type W = ListBoxTextWidget;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        if let Some(mut widget) = widget {
            let prev_layout = widget.style.layout_style().color(Color::TRANSPARENT);
            let next_layout = self.style.layout_style().color(Color::TRANSPARENT);
            let layout_changed = widget.content != self.content || prev_layout != next_layout;
            let render_changed = layout_changed || widget.style != self.style;

            widget.content = self.content.clone();
            widget.style = self.style.clone();

            let mut dirty = Dirty::empty();
            if layout_changed {
                dirty |= Dirty::LAYOUT;
            }
            if render_changed {
                dirty |= Dirty::RENDER;
            }
            (widget, dirty)
        } else {
            (
                Box::new(ListBoxTextWidget {
                    content: self.content.clone(),
                    style: self.style.clone(),
                }),
                Dirty::empty(),
            )
        }
    }
}

struct ListBoxTextWidget {
    content: String,
    style: ListBoxTextStyle,
}

impl Widget for ListBoxTextWidget {
    type V = ListBoxText;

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
}

impl WidgetInput for ListBoxTextWidget {}

impl WidgetRender for ListBoxTextWidget {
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

#[derive(Debug, Clone)]
struct ListBoxEntry {
    disabled: bool,
    primary: ListBoxText,
    secondary: Option<ListBoxText>,
}

/// Non-virtual selectable list control supporting single-selection ([`ListBox::single`])
/// and multi-selection ([`ListBox::multi`]).
///
/// Designed to work standalone or inside a [`ScrollArea`](super::ScrollArea): it always
/// reports its natural content height during measurement and lets wheel scroll events
/// propagate to ancestors.
#[derive(Clone)]
pub struct ListBox {
    entries: Vec<ListBoxEntry>,
    selection: Selection,
    disabled: bool,
    style: Option<ListBoxStyle>,
    key: Option<u64>,
    label: Option<String>,
}

impl ListBox {
    /// Creates a single-selection `ListBox` with `items` and the currently `selected` row index.
    #[must_use]
    pub fn single(items: impl Into<Vec<ListBoxItem>>, selected: Option<usize>) -> Self {
        let items = items.into();
        let selection = Selection::Single {
            selected,
            on_select: None,
        };
        Self::from_parts(items, selection)
    }

    /// Creates a multi-selection `ListBox` with `items` and the currently `selected` row indices.
    ///
    /// Out-of-range indices are filtered out and the stored selection is normalized to sorted,
    /// deduplicated ascending order.
    #[must_use]
    pub fn multi(items: impl Into<Vec<ListBoxItem>>, selected: impl Into<Vec<usize>>) -> Self {
        let items = items.into();
        let len = items.len();
        let mut normalized: Vec<usize> = selected
            .into()
            .into_iter()
            .filter(|&i| i < len)
            .collect();
        normalized.sort_unstable();
        normalized.dedup();
        let selection = Selection::Multi {
            selected: normalized,
            on_change: None,
        };
        Self::from_parts(items, selection)
    }

    fn from_parts(items: Vec<ListBoxItem>, selection: Selection) -> Self {
        let entries = items
            .into_iter()
            .enumerate()
            .map(|(idx, item)| {
                let is_selected = selection.is_selected(idx);
                ListBoxEntry {
                    disabled: item.disabled,
                    primary: ListBoxText {
                        content: item.label,
                        style: ListBoxTextStyle::Inherited(ListBoxTextRole {
                            secondary: false,
                            disabled: item.disabled,
                            selected: is_selected,
                        }),
                    },
                    secondary: item.secondary.map(|sec| ListBoxText {
                        content: sec,
                        style: ListBoxTextStyle::Inherited(ListBoxTextRole {
                            secondary: true,
                            disabled: item.disabled,
                            selected: is_selected,
                        }),
                    }),
                }
            })
            .collect();
        Self {
            entries,
            selection,
            disabled: false,
            style: None,
            key: None,
            label: None,
        }
    }

    /// Registers a single-selection callback invoked with the chosen row index when constructed
    /// via [`ListBox::single`]. Ignored on [`ListBox::multi`].
    #[must_use]
    pub fn on_select(mut self, handler: impl Fn(usize) + utils::MaybeSendSync + 'static) -> Self {
        if let Selection::Single { on_select, .. } = &mut self.selection {
            *on_select = Some(Arc::new(handler));
        }
        self
    }

    /// Registers a multi-selection callback invoked with the updated sorted, deduplicated
    /// selection indices when constructed via [`ListBox::multi`]. Ignored on [`ListBox::single`].
    #[must_use]
    pub fn on_change(
        mut self,
        handler: impl Fn(Vec<usize>) + utils::MaybeSendSync + 'static,
    ) -> Self {
        if let Selection::Multi { on_change, .. } = &mut self.selection {
            *on_change = Some(Arc::new(handler));
        }
        self
    }

    /// Disables pointer and keyboard interaction for the entire list.
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self.sync_text_styles();
        self
    }

    /// Replaces the [`ListBoxStyle`].
    #[must_use]
    pub fn style(mut self, style: ListBoxStyle) -> Self {
        self.style = Some(style);
        self.sync_text_styles();
        self
    }

    /// Applies a [`ListBoxStyle`] derived from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(ListBoxStyle::from_palette(palette))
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
        for (idx, entry) in self.entries.iter_mut().enumerate() {
            let row_disabled = self.disabled || entry.disabled;
            let is_selected = self.selection.is_selected(idx);

            entry.primary.style = match &self.style {
                Some(style) => ListBoxTextStyle::Explicit(resolve_primary_style(
                    style,
                    row_disabled,
                    is_selected,
                )),
                None => ListBoxTextStyle::Inherited(ListBoxTextRole {
                    secondary: false,
                    disabled: row_disabled,
                    selected: is_selected,
                }),
            };

            if let Some(sec) = entry.secondary.as_mut() {
                sec.style = match &self.style {
                    Some(style) => ListBoxTextStyle::Explicit(resolve_secondary_style(
                        style,
                        row_disabled,
                        is_selected,
                    )),
                    None => ListBoxTextStyle::Inherited(ListBoxTextRole {
                        secondary: true,
                        disabled: row_disabled,
                        selected: is_selected,
                    }),
                };
            }
        }
    }
}

fn resolve_primary_style(style: &ListBoxStyle, disabled: bool, selected: bool) -> TextStyle {
    if disabled {
        style.text_style.clone().color(style.disabled_text_color)
    } else if selected {
        style.text_style.clone().color(style.selected_text_color)
    } else {
        style.text_style.clone()
    }
}

fn resolve_secondary_style(style: &ListBoxStyle, disabled: bool, selected: bool) -> TextStyle {
    if disabled {
        style
            .secondary_style
            .clone()
            .color(style.disabled_text_color)
    } else if selected {
        style
            .secondary_style
            .clone()
            .color(style.selected_text_color.with_alpha(0.82))
    } else {
        style.secondary_style.clone()
    }
}

impl fmt::Debug for ListBox {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ListBox")
            .field("item_count", &self.entries.len())
            .field("selection", &self.selection)
            .field("disabled", &self.disabled)
            .field("style", &self.style)
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl View for ListBox {
    type W = ListBoxWidget;
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let items: Vec<_> = self
            .entries
            .iter()
            .map(|e| ChoiceItem {
                disabled: e.disabled,
                data: RowData {
                    has_secondary: e.secondary.is_some(),
                },
            })
            .collect();
        let selection = self.selection.clone();
        let (widget, dirty) = if let Some(mut widget) = widget {
            let layout_changed = widget.choice.items().len() != items.len()
                || widget
                    .choice
                    .items()
                    .iter()
                    .zip(&items)
                    .any(|(a, b)| a.data.has_secondary != b.data.has_secondary)
                || style_padding(widget.style.as_ref()) != style_padding(self.style.as_ref())
                || style_row_padding(widget.style.as_ref())
                    != style_row_padding(self.style.as_ref())
                || style_row_gap(widget.style.as_ref()) != style_row_gap(self.style.as_ref());
            let redraw = widget.choice.update(items, selection, self.disabled);
            let dirty = if layout_changed {
                Dirty::LAYOUT | Dirty::RENDER
            } else if redraw || widget.style != self.style {
                Dirty::RENDER
            } else {
                Dirty::empty()
            };

            widget.style = self.style.clone();
            (widget, dirty)
        } else {
            (
                Box::new(ListBoxWidget {
                    choice: ChoiceState::new(items, selection, self.disabled),

                    style: self.style.clone(),
                    row_rects: Vec::new(),
                }),
                Dirty::empty(),
            )
        };
        ctx.children(|children| {
            for entry in &self.entries {
                children.child(&entry.primary);
                if let Some(secondary) = &entry.secondary {
                    children.child(secondary);
                }
            }
        });
        (widget, dirty)
    }
}

#[derive(PartialEq)]
struct RowData {
    has_secondary: bool,
}

pub struct ListBoxWidget {
    choice: ChoiceState<RowData>,

    style: Option<ListBoxStyle>,
    row_rects: Vec<ItemRect>,
}

#[inline]
#[must_use]
fn style_padding(style: Option<&ListBoxStyle>) -> EdgeInsets {
    style.map_or_else(|| EdgeInsets::all(4.0), |s| s.padding)
}

#[inline]
#[must_use]
fn style_row_padding(style: Option<&ListBoxStyle>) -> EdgeInsets {
    style.map_or_else(|| EdgeInsets::symmetric(10.0, 8.0), |s| s.row_padding)
}

#[inline]
#[must_use]
fn style_row_gap(style: Option<&ListBoxStyle>) -> f32 {
    sanitize_non_negative(style.map_or(2.0, |s| s.row_gap))
}

impl ListBoxWidget {
    #[inline]
    #[must_use]
    fn padding(&self) -> EdgeInsets {
        style_padding(self.style.as_ref())
    }

    #[inline]
    #[must_use]
    fn row_padding(&self) -> EdgeInsets {
        style_row_padding(self.style.as_ref())
    }

    #[inline]
    #[must_use]
    fn row_gap(&self) -> f32 {
        style_row_gap(self.style.as_ref())
    }
}

impl Widget for ListBoxWidget {
    type V = ListBox;

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let pad = self.padding();
        let row_pad = self.row_padding();
        let gap = self.row_gap();

        if children.is_empty() {
            return sanitize_measured(
                Bounds::xy(pad.horizontal(), pad.vertical()),
                Bounds::xy(pad.horizontal(), pad.vertical()),
                Bounds::xy(Constraints::UNBOUNDED, pad.vertical()),
            );
        }

        let [_, cx_max] = sanitize_range(constraints.x);
        let horiz_chrome = pad.horizontal() + row_pad.horizontal();
        let text_max_w = if cx_max.is_finite() {
            (cx_max - horiz_chrome).max(0.0)
        } else {
            Constraints::UNBOUNDED
        };
        let text_constraints = Constraints::new(
            [0.0, text_max_w],
            [0.0, Constraints::UNBOUNDED],
            constraints.z,
        );

        let mut row_count = 0usize;
        let mut max_row_min_w = 0.0_f32;
        let mut max_row_pref_w = 0.0_f32;
        let mut total_min_h = 0.0_f32;
        let mut total_pref_h = 0.0_f32;

        let mut row_idx = 0usize;
        let mut pending_primary: Option<Measured> = None;

        let mut finalize_row = |primary: Measured, secondary: Option<Measured>| {
            row_count += 1;
            let (sec_min_x, sec_pref_x, sec_min_h, sec_pref_h) = match secondary {
                Some(sm) => (
                    sm.min.x,
                    sm.preferred.x,
                    SECONDARY_LINE_GAP + sm.min.y,
                    SECONDARY_LINE_GAP + sm.preferred.y,
                ),
                None => (0.0, 0.0, 0.0, 0.0),
            };
            max_row_min_w = max_row_min_w.max(row_pad.horizontal() + primary.min.x.max(sec_min_x));
            max_row_pref_w =
                max_row_pref_w.max(row_pad.horizontal() + primary.preferred.x.max(sec_pref_x));
            total_min_h += row_pad.vertical() + primary.min.y + sec_min_h;
            total_pref_h += row_pad.vertical() + primary.preferred.y + sec_pref_h;
        };

        children.for_each(|_, mut child| {
            let tm = child.measure(text_constraints, ctx);
            if let Some(primary) = pending_primary.take() {
                finalize_row(primary, Some(tm));
                row_idx += 1;
            } else if self
                .choice
                .items()
                .get(row_idx)
                .is_some_and(|m| m.data.has_secondary)
            {
                pending_primary = Some(tm);
            } else {
                finalize_row(tm, None);
                row_idx += 1;
            }
        });

        if let Some(primary) = pending_primary.take() {
            finalize_row(primary, None);
        }

        let gaps = gap * row_count.saturating_sub(1) as f32;
        let min_h = pad.vertical() + total_min_h + gaps;
        let pref_h = pad.vertical() + total_pref_h + gaps;
        sanitize_measured(
            Bounds::xy(pad.horizontal() + max_row_min_w, min_h),
            Bounds::xy(pad.horizontal() + max_row_pref_w, pref_h),
            Bounds::xy(Constraints::UNBOUNDED, pref_h),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let pad = self.padding();
        let row_pad = self.row_padding();
        let gap = self.row_gap();

        let inner_x = pad.left();
        let inner_w = (bounds.x - pad.horizontal()).max(0.0);
        let text_x = inner_x + row_pad.left();
        let text_avail_w = (inner_w - row_pad.horizontal()).max(0.0);
        let text_constraints = Constraints::new(
            [0.0, text_avail_w],
            [0.0, Constraints::UNBOUNDED],
            [0.0, bounds.z.max(0.0)],
        );

        let mut next_rects = Vec::with_capacity(self.choice.items().len());
        let mut cursor_y = pad.top();
        let mut row_idx = 0usize;
        let mut pending_row: Option<(f32, f32)> = None;

        children.for_each(|_, mut child| {
            let tm = child.measure(text_constraints, ctx);
            let tw = resolve_axis_fit(text_avail_w, tm.min.x, tm.max.x);
            let th = tm.preferred.y.max(0.0);

            if let Some((row_y, primary_h)) = pending_row.take() {
                let sec_y = row_y + row_pad.top() + primary_h + SECONDARY_LINE_GAP;
                child.layout(
                    Position {
                        bounds: Bounds::new(tw, th, tm.preferred.z),
                        affine: Matrix4::new_translation(&Vector3::new(text_x, sec_y, 0.0)),
                    },
                    ctx,
                );
                let row_h = row_pad.vertical() + primary_h + SECONDARY_LINE_GAP + th;
                next_rects.push(ItemRect {
                    x: inner_x,
                    y: row_y,
                    w: inner_w,
                    h: row_h,
                });
                cursor_y = row_y + row_h;
                row_idx += 1;
            } else {
                if row_idx > 0 {
                    cursor_y += gap;
                }
                let row_y = cursor_y;
                child.layout(
                    Position {
                        bounds: Bounds::new(tw, th, tm.preferred.z),
                        affine: Matrix4::new_translation(&Vector3::new(
                            text_x,
                            row_y + row_pad.top(),
                            0.0,
                        )),
                    },
                    ctx,
                );
                if self
                    .choice
                    .items()
                    .get(row_idx)
                    .is_some_and(|m| m.data.has_secondary)
                {
                    pending_row = Some((row_y, th));
                } else {
                    let row_h = row_pad.vertical() + th;
                    next_rects.push(ItemRect {
                        x: inner_x,
                        y: row_y,
                        w: inner_w,
                        h: row_h,
                    });
                    cursor_y = row_y + row_h;
                    row_idx += 1;
                }
            }
        });

        if let Some((row_y, primary_h)) = pending_row.take() {
            let row_h = row_pad.vertical() + primary_h;
            next_rects.push(ItemRect {
                x: inner_x,
                y: row_y,
                w: inner_w,
                h: row_h,
            });
        }

        if self.row_rects != next_rects {
            self.row_rects = next_rects;
            LayoutEffect::RenderChanged
        } else {
            LayoutEffect::Unchanged
        }
    }
}

impl WidgetInput for ListBoxWidget {
    fn input(
        &mut self,
        _bounds: Bounds,
        event: &DeviceEvent,
        _ctx: &mut Context<'_>,
    ) -> InputEffect {
        self.choice.input(ChoiceKind::List, event, |pos| {
            self.row_rects.iter().position(|rect| rect.contains(pos))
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
            self.row_rects.iter().position(|rect| rect.contains(pos))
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

impl WidgetRender for ListBoxWidget {
    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        if !has_positive_xy(bounds) {
            return draw;
        }

        let inherited_style;
        let style = match &self.style {
            Some(style) => style,
            None => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                inherited_style = ListBoxStyle::from_palette(&palette);
                &inherited_style
            }
        };

        // 1. Outer list container background and border.
        let mut container =
            ShapeStyle::rounded_corners(style.radius).fill(style.background);
        let bw = sanitize_non_negative(style.border_width);
        if bw > 0.0 && !style.border_color.is_transparent() {
            container = container.stroke(bw, style.border_color);
        }
        paint_visual_at(&container, bounds, [0.0, 0.0], ctx, &mut draw);

        let show_ring = self.choice.focus_visible();
        let active = self.choice.active();

        // 2. Per-row selection fill, hover tint, and active-descendant focus ring.
        for (i, rect) in self.row_rects.iter().enumerate() {
            if rect.w <= 0.0 || rect.h <= 0.0 {
                continue;
            }
            let is_disabled = !self.choice.enabled(i);
            let is_selected = self.choice.selected(i);
            let is_hovered = !is_disabled && self.choice.hovered(i);
            let is_pressed = !is_disabled && self.choice.pressed(i, active);
            let is_active_ring = show_ring && active == Some(i);

            let row_fill = if is_selected {
                if is_disabled {
                    style.row_selected_bg.lerp(style.background, 0.55)
                } else if is_pressed {
                    style.row_selected_bg.lerp(Color::BLACK, 0.12)
                } else if is_hovered {
                    style.row_selected_hover_bg
                } else {
                    style.row_selected_bg
                }
            } else if is_pressed {
                style.row_hover_bg.lerp(Color::BLACK, 0.08)
            } else if is_hovered {
                style.row_hover_bg
            } else {
                Color::TRANSPARENT
            };

            if !row_fill.is_transparent() || is_active_ring {
                let mut shape = ShapeStyle::rounded_corners(style.row_radius);
                if !row_fill.is_transparent() {
                    shape = shape.fill(row_fill);
                }
                if is_active_ring {
                    shape = shape.stroke(FOCUS_RING_WIDTH, style.active_ring_color);
                }
                paint_visual_at(
                    &shape,
                    Bounds::xy(rect.w, rect.h),
                    [rect.x, rect.y],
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
    fn list_box_navigation_before_the_parent_updates_selection() {
        let changes = Arc::new(Mutex::new(Vec::new()));
        let log = changes.clone();
        let view = ListBox::single(vec![ListBoxItem::new("A"), ListBoxItem::new("B")], Some(0))
            .on_select(move |i| log.lock().expect("lock").push(i));
        let (mut ui, env) = setup_ui(&view, Bounds::xy(240.0, 120.0));

        for key in [
            NamedKey::Tab,
            NamedKey::ArrowRight,
            NamedKey::ArrowUp,
            NamedKey::ArrowDown,
        ] {
            let event = key_event(
                Key::Named(key),
                ElementState::Pressed(1),
                Modifiers::empty(),
            );
            let _ = ui.input(&event, env);
        }
        assert_eq!(*changes.lock().expect("lock"), vec![1]);
    }

    #[test]
    fn listbox_single_click_keyboard_nav_disabled_skip_and_modifier_passthrough() {
        let selected_log = Arc::new(Mutex::new(Vec::new()));
        let bubbled = Arc::new(Mutex::new(Vec::new()));

        let make = |selected: Option<usize>| {
            let selected_c = Arc::clone(&selected_log);
            let bubbled_c = Arc::clone(&bubbled);
            KeyArea::new(
                ListBox::single(
                    vec![
                        ListBoxItem::new("First"),
                        ListBoxItem::new("Locked").disabled(true),
                        ListBoxItem::new("Third"),
                    ],
                    selected,
                )
                .key(33)
                .label("single-list")
                .on_select(move |idx| selected_c.lock().expect("lock").push(idx)),
            )
            .on_key_down(move |key| {
                bubbled_c
                    .lock()
                    .expect("lock")
                    .push((key.logical_key().clone(), key.modifiers()));
                Propagation::Continue
            })
        };

        let standalone = ListBox::single(vec![ListBoxItem::new("One")], None)
            .key(33)
            .label("single-list");
        assert_eq!(View::key(&standalone), Some(33));
        assert_eq!(View::label(&standalone), Some("single-list"));
        assert!(format!("{standalone:?}").contains("ListBox"));

        let (mut ui, env) = setup_ui(&make(Some(0)), Bounds::xy(220.0, 200.0));
        let mut device = DeviceEventState::default();

        // Row 0 starts at y = 4.0 (height ~33.5px); row 1 is disabled (~39.5..73); row 2 (~75..109).
        move_mouse(&mut device, &mut ui, [40.0, 18.0], env);
        assert_eq!(ui.cursor_icon(), CursorIcon::Pointer);

        // Clicking row 2 emits 2.
        click_at(&mut device, &mut ui, [40.0, 90.0], env);
        assert_eq!(*selected_log.lock().expect("lock"), vec![2]);

        ui.update(&make(Some(2)), env);
        let _ = ui.poll(env);

        // Tab focuses the ListBox; ArrowUp skips disabled row 1 -> selects 0; End -> 2; Home -> 0.
        let tab = key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(1), Modifiers::empty());
        let _ = ui.input(&tab, env);

        for (key, expected) in [
            (NamedKey::ArrowUp, 0),
            (NamedKey::End, 2),
            (NamedKey::Home, 0),
        ] {
            let ev = key_event(Key::Named(key), ElementState::Pressed(1), Modifiers::empty());
            let _ = ui.input(&ev, env);
            ui.update(&make(Some(expected)), env);
            let _ = ui.poll(env);
        }
        assert_eq!(*selected_log.lock().expect("lock"), vec![2, 0, 2, 0]);

        // Modifier shortcuts (Alt+Home, Ctrl+ArrowDown) pass through cleanly.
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

        assert_eq!(selected_log.lock().expect("lock").len(), 4);
        assert_eq!(bubbled.lock().expect("lock").len(), 2);
    }

    #[test]
    fn listbox_multi_moves_active_cursor_with_arrows_and_toggles_with_space_enter_and_click() {
        let emitted = Arc::new(Mutex::new(Vec::<Vec<usize>>::new()));

        let make = |selected: Vec<usize>| {
            let emitted_c = Arc::clone(&emitted);
            ListBox::multi(
                vec![
                    ListBoxItem::new("Alpha").secondary("First item"),
                    ListBoxItem::new("Beta").disabled(true),
                    ListBoxItem::new("Gamma").secondary("Third item"),
                    ListBoxItem::new("Delta"),
                ],
                selected,
            )
            .on_change(move |sel| emitted_c.lock().expect("lock").push(sel))
        };

        // Unsorted + duplicate + out-of-range input is normalized.
        let (mut ui, env) = setup_ui(&make(vec![2, 2, 99]), Bounds::xy(240.0, 260.0));

        // Tab focuses ListBox; initial active cursor starts at first selected (2).
        let tab = key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(1), Modifiers::empty());
        let _ = ui.input(&tab, env);

        // ArrowUp from 2 skips disabled 1 -> moves active cursor to 0 WITHOUT emitting on_change.
        let up = key_event(
            Key::Named(NamedKey::ArrowUp),
            ElementState::Pressed(1),
            Modifiers::empty(),
        );
        let _ = ui.input(&up, env);
        assert!(emitted.lock().expect("lock").is_empty());

        // Space toggles active row 0 -> emits sorted [0, 2].
        let space_down = key_event(
            Key::Character(" ".into()),
            ElementState::Pressed(1),
            Modifiers::empty(),
        );
        let _ = ui.input(&space_down, env);
        let space_up = key_event(
            Key::Character(" ".into()),
            ElementState::Released(1),
            Modifiers::empty(),
        );
        let _ = ui.input(&space_up, env);
        assert_eq!(*emitted.lock().expect("lock"), vec![vec![0, 2]]);

        ui.update(&make(vec![0, 2]), env);
        let _ = ui.poll(env);

        // End moves active cursor to 3; Enter toggles 3 -> emits [0, 2, 3].
        let end = key_event(Key::Named(NamedKey::End), ElementState::Pressed(1), Modifiers::empty());
        let _ = ui.input(&end, env);
        let enter = key_event(
            Key::Named(NamedKey::Enter),
            ElementState::Pressed(1),
            Modifiers::empty(),
        );
        let _ = ui.input(&enter, env);
        assert_eq!(*emitted.lock().expect("lock"), vec![vec![0, 2], vec![0, 2, 3]]);

        // Clicking row 0 toggles 0 off -> emits [2, 3].
        ui.update(&make(vec![0, 2, 3]), env);
        let _ = ui.poll(env);
        let mut device = DeviceEventState::default();
        click_at(&mut device, &mut ui, [40.0, 18.0], env);
        assert_eq!(
            *emitted.lock().expect("lock"),
            vec![vec![0, 2], vec![0, 2, 3], vec![2, 3]]
        );
    }

    #[test]
    fn listbox_renders_container_selected_row_secondary_text_and_respects_palette_and_disabled() {
        let dark = ListBoxStyle::from_palette(&ControlPalette::dark());
        let light = ListBoxStyle::from_palette(&ControlPalette::light());
        assert_eq!(ListBoxStyle::default(), dark);
        assert_ne!(dark.background, light.background);

        let list = ListBox::single(
            vec![
                ListBoxItem::new("Primary").secondary("Supporting caption"),
                ListBoxItem::new("Second"),
            ],
            Some(0),
        )
        .palette(&ControlPalette::light());

        let (mut ui, env) = setup_ui(&list, Bounds::xy(240.0, 160.0));
        let scene = ui.render(env).expect("render");
        // Container fill + container border + selected row fill >= 3 objects.
        assert!(scene.phases[0].objects.len() >= 3);

        // Disabled ListBox ignores pointer clicks.
        let emitted = Arc::new(Mutex::new(Vec::new()));
        let emitted_c = Arc::clone(&emitted);
        let disabled = ListBox::single(vec![ListBoxItem::new("A"), ListBoxItem::new("B")], None)
            .disabled(true)
            .on_select(move |i| emitted_c.lock().expect("lock").push(i));
        ui.update(&disabled, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(240.0, 120.0), env);
        let mut device = DeviceEventState::default();
        click_at(&mut device, &mut ui, [40.0, 18.0], env);
        assert!(emitted.lock().expect("lock").is_empty());
    }

    #[test]
    fn listbox_inherits_palette_for_surface_and_row_texts_switches_live_shadows_and_respects_overrides() {
        use matcha_better_tree::provide::Provide;

        let env = FrameEnv::default();
        let bounds = Bounds::xy(240.0, 160.0);
        let items = vec![
            ListBoxItem::new("Primary").secondary("Supporting caption"),
            ListBoxItem::new("Second").secondary("Muted details"),
        ];

        let mut borderless = ControlPalette::light();
        borderless.border = Color::TRANSPARENT;

        // Inherited ListBox updates container, border, and row text children live Dark -> Light.
        let list = ListBox::single(items.clone(), Some(0));
        let mut ui = StandaloneUi::new();
        ui.update(&Provide::new(ControlPalette::dark(), list.clone()), env);
        let _ = ui.poll(env);
        ui.layout(bounds, env);
        let dark_scene = ui.render(env).expect("dark");
        let dark_count = dark_scene.phases[0].objects.len();

        ui.update(&Provide::new(ControlPalette::light(), list.clone()), env);
        let _ = ui.poll(env);
        let light_scene = ui.render(env).expect("light");

        assert_ne!(
            dark_scene.phases[0].objects[0].texture,
            light_scene.phases[0].objects[0].texture
        );
        assert_ne!(
            dark_scene.phases[0].objects.last().expect("row text").texture,
            light_scene.phases[0].objects.last().expect("row text").texture
        );

        ui.update(&Provide::new(borderless, list), env);
        let _ = ui.poll(env);
        let borderless_scene = ui.render(env).expect("borderless");
        assert_eq!(borderless_scene.phases[0].objects.len(), dark_count - 1);

        // Subtree shadowing: inner Provide overrides outer Provide and prunes outer changes.
        let shadow_list = ListBox::single(items.clone(), Some(0));
        let mut shadow_ui = StandaloneUi::new();
        shadow_ui.update(
            &Provide::new(
                ControlPalette::dark(),
                Provide::new(borderless, shadow_list.clone()),
            ),
            env,
        );
        let _ = shadow_ui.poll(env);
        shadow_ui.layout(bounds, env);
        let shadow_1 = shadow_ui.render(env).expect("shadow 1");
        assert_eq!(shadow_1.phases[0].objects.len(), dark_count - 1);

        shadow_ui.update(
            &Provide::new(
                ControlPalette::light(),
                Provide::new(borderless, shadow_list),
            ),
            env,
        );
        let _ = shadow_ui.poll(env);
        let shadow_2 = shadow_ui.render(env).expect("shadow 2");
        assert_eq!(
            shadow_1.phases[0].objects[0].texture,
            shadow_2.phases[0].objects[0].texture
        );

        // Explicit .palette(&dark) ignores ancestor Provide switches (including row texts).
        let explicit = ListBox::single(items, Some(0)).palette(&ControlPalette::dark());
        let mut exp_ui = StandaloneUi::new();
        exp_ui.update(&Provide::new(ControlPalette::dark(), explicit.clone()), env);
        let _ = exp_ui.poll(env);
        exp_ui.layout(bounds, env);
        let exp_dark = exp_ui.render(env).expect("exp dark");
        exp_ui.update(&Provide::new(borderless, explicit), env);
        let _ = exp_ui.poll(env);
        let exp_light = exp_ui.render(env).expect("exp light");
        assert_eq!(exp_light.phases[0].objects.len(), dark_count);
        assert_eq!(
            exp_dark.phases[0].objects[0].texture,
            exp_light.phases[0].objects[0].texture
        );
        assert_eq!(
            exp_dark.phases[0].objects.last().expect("row text").texture,
            exp_light.phases[0].objects.last().expect("row text").texture
        );
    }
}
