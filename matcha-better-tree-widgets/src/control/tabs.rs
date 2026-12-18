//! Tabbed navigation control ([`Tabs`], [`TabItem`], and [`TabsStyle`]).
//!
//! `Tabs` renders a horizontal tab bar with an active bottom indicator, hover tint,
//! keyboard `focus_visible` ring, separator hairline, and only the currently selected
//! tab's panel view underneath. Active-tab selection is strictly controlled by the caller
//! (single source of truth), emitting proposed index changes through [`Tabs::on_change`].
//! Its retained `Widget` implementations stay private behind [`View::build`].

use std::fmt;
use std::sync::Arc;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    AnyView, Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, FocusReason, HitPolicy,
    InputEffect, LayoutEffect, MeasureChildren, MouseRay, Paint, PointerCapture, Presence,
    Propagation, View, Widget, WidgetEvent,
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
use crate::model::{Color, CornerRadius, FontWeight, ShapeStyle, Text, TextStyle, TextWrap};

use super::style::{
    ControlPalette, FOCUS_RING_WIDTH, control_text_style, paint_visual_at, resolve_axis_fit,
};

const TAB_BAR_HAIRLINE_HEIGHT: f32 = 1.0;
const TAB_HOVER_TOP_RADIUS: f32 = 6.0;
const TAB_FOCUS_RING_RADIUS: f32 = 4.0;

/// Single tab entry pairing a header label, disabled state, and panel [`View`].
pub struct TabItem {
    /// Text label displayed in the tab bar header.
    pub label: String,
    /// Disables pointer and keyboard selection for this tab when `true`.
    pub disabled: bool,
    content: Box<dyn AnyView>,
}

impl TabItem {
    /// Creates an enabled [`TabItem`] with `label` and `content` panel view.
    #[must_use]
    pub fn new(label: impl Into<String>, content: impl View) -> Self {
        Self {
            label: label.into(),
            disabled: false,
            content: Box::new(content),
        }
    }

    /// Marks this tab as disabled (unselectable via pointer or keyboard).
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }
}

impl fmt::Debug for TabItem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TabItem")
            .field("label", &self.label)
            .field("disabled", &self.disabled)
            .finish_non_exhaustive()
    }
}

/// Complete visual and spacing descriptor for [`Tabs`].
#[derive(Debug, Clone, PartialEq)]
pub struct TabsStyle {
    /// Background fill color of the top tab bar strip.
    pub bar_bg: Color,
    /// Hairline separator color painted along the bottom edge of the tab bar.
    pub bar_border: Color,
    /// Inner padding around each tab's header label (default `14.0` horizontal, `8.0` vertical).
    pub tab_padding: EdgeInsets,
    /// Horizontal gap between adjacent tabs in logical pixels (default `4.0`).
    pub tab_gap: f32,
    /// Inner padding surrounding the active tab panel below the tab bar (default `12.0` uniform).
    pub panel_padding: EdgeInsets,
    /// Height of the active tab bottom indicator bar in logical pixels (default `2.0`).
    pub indicator_height: f32,
    /// Fill color of the active tab bottom indicator bar.
    pub indicator_color: Color,
    /// Background tint painted behind a hovered enabled tab.
    pub hover_bg: Color,
    /// Base typography used for inactive enabled tab labels.
    pub text_style: TextStyle,
    /// Foreground text color used for the active tab label.
    pub active_text_color: Color,
    /// Foreground text color used for disabled tab labels.
    pub disabled_text_color: Color,
    /// Keyboard focus-visible outline color drawn around the focused active tab.
    pub focus_ring_color: Color,
}

impl TabsStyle {
    /// Derives a [`TabsStyle`] from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            bar_bg: palette.surface_subtle,
            bar_border: palette.border,
            tab_padding: EdgeInsets::symmetric(14.0, 8.0),
            tab_gap: 4.0,
            panel_padding: EdgeInsets::all(12.0),
            indicator_height: 2.0,
            indicator_color: palette.accent,
            hover_bg: palette.surface_hover,
            text_style: control_text_style(palette.text_muted).font_weight(FontWeight::MEDIUM),
            active_text_color: palette.text,
            disabled_text_color: palette.disabled_fg,
            focus_ring_color: palette.focus_ring,
        }
    }
}

impl Default for TabsStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::dark())
    }
}

/// Controlled tabbed navigation view displaying a top tab strip and the active tab's panel.
///
/// The caller owns the active tab index; pointer clicks and active-descendant keyboard
/// navigation (`ArrowLeft`, `ArrowRight`, `Home`, `End`, skipping disabled tabs) propose
/// the next index through [`Tabs::on_change`]. Only the active tab's panel is mounted in
/// the widget tree, keyed by tab index so switching tabs mounts and unmounts panels cleanly.
pub struct Tabs {
    bar: TabBar,
    panels: Vec<TabPanelSlot>,
    key: Option<u64>,
    label: Option<String>,
}

impl Tabs {
    /// Creates a controlled `Tabs` view with `selected` as the active tab index.
    #[must_use]
    pub fn new(selected: usize) -> Self {
        Self {
            bar: TabBar {
                tabs: Vec::new(),
                selected,
                style: TabsStyle::default(),
                on_change: None,
            },
            panels: Vec::new(),
            key: None,
            label: None,
        }
    }

    /// Appends an enabled tab with `label` and `content` panel view.
    #[must_use]
    pub fn tab(self, label: impl Into<String>, content: impl View) -> Self {
        self.tab_item(TabItem::new(label, content))
    }

    /// Appends a configured [`TabItem`] (supporting disabled state).
    #[must_use]
    pub fn tab_item(mut self, item: TabItem) -> Self {
        let index = self.panels.len();
        self.bar.push_tab(index, item.label, item.disabled);
        self.panels.push(TabPanelSlot {
            index,
            content: item.content,
        });
        self
    }

    /// Replaces the [`TabsStyle`].
    #[must_use]
    pub fn style(mut self, style: TabsStyle) -> Self {
        self.bar.style = style;
        self.bar.sync_label_styles();
        self
    }

    /// Applies a [`TabsStyle`] derived from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(TabsStyle::from_palette(palette))
    }

    /// Registers a callback invoked with the newly requested tab index on click or keyboard navigation.
    #[must_use]
    pub fn on_change(
        mut self,
        handler: impl Fn(usize) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.bar.on_change = Some(Arc::new(handler));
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

impl fmt::Debug for Tabs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tabs")
            .field("selected", &self.bar.selected)
            .field("tab_count", &self.panels.len())
            .field("style", &self.bar.style)
            .field("has_on_change", &self.bar.on_change.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

const CHILD_BAR: u8 = 0;
const CHILD_PANEL: u8 = 1;

impl View for Tabs {
    type ChildData = u8;

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        TabsWidget {
            panel_padding: self.bar.style.panel_padding,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, Self::ChildData>) {
        children.child_with(&self.bar, CHILD_BAR);
        if let Some(active) = self.bar.active_index()
            && let Some(panel) = self.panels.get(active)
        {
            children.child_with(panel, CHILD_PANEL);
        }
    }
}

struct TabsWidget {
    panel_padding: EdgeInsets,
}

impl Widget for TabsWidget {
    type V = Tabs;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        if self.panel_padding != view.bar.style.panel_padding {
            self.panel_padding = view.bar.style.panel_padding;
            Dirty::LAYOUT
        } else {
            Dirty::empty()
        }
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::PASSTHROUGH
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, u8>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let [cx_min, cx_max] = sanitize_range(constraints.x);
        let cy_max = sanitize_limit(constraints.y[1]);
        let bar_constraints = Constraints::new([cx_min, cx_max], [0.0, cy_max], constraints.z);

        let mut bar_m = Measured::default();
        let mut panel_m = None;
        children.for_each(|&role, mut child| match role {
            CHILD_BAR => {
                bar_m = child.measure(bar_constraints, ctx);
            }
            CHILD_PANEL => {
                let rem_y_max = if cy_max.is_finite() {
                    (cy_max - bar_m.preferred.y).max(0.0)
                } else {
                    Constraints::UNBOUNDED
                };
                let panel_outer = Constraints::new([cx_min, cx_max], [0.0, rem_y_max], constraints.z);
                let panel_inner = self.panel_padding.deflate_constraints(panel_outer);
                panel_m = Some(self.panel_padding.inflate_measured(child.measure(panel_inner, ctx)));
            }
            _ => {}
        });

        let Some(pm) = panel_m else {
            return bar_m;
        };

        let max_x = if bar_m.max.x.is_finite() && pm.max.x.is_finite() {
            bar_m.max.x.max(pm.max.x)
        } else {
            Constraints::UNBOUNDED
        };
        let max_y = if bar_m.max.y.is_finite() && pm.max.y.is_finite() {
            bar_m.max.y + pm.max.y
        } else {
            Constraints::UNBOUNDED
        };

        sanitize_measured(
            Bounds::new(
                bar_m.min.x.max(pm.min.x),
                bar_m.min.y + pm.min.y,
                bar_m.min.z.max(pm.min.z),
            ),
            Bounds::new(
                bar_m.preferred.x.max(pm.preferred.x),
                bar_m.preferred.y + pm.preferred.y,
                bar_m.preferred.z.max(pm.preferred.z),
            ),
            Bounds::new(max_x, max_y, bar_m.max.z.max(pm.max.z)),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, u8>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let avail_w = bounds.x.max(0.0);
        let avail_h = bounds.y.max(0.0);
        let z_range = [0.0, bounds.z.max(0.0)];
        let bar_constraints = Constraints::new([0.0, avail_w], [0.0, avail_h], z_range);

        let mut bar_h = 0.0;
        children.for_each(|&role, mut child| match role {
            CHILD_BAR => {
                let bm = child.measure(bar_constraints, ctx);
                bar_h = bm.preferred.y.min(avail_h).max(0.0);
                child.layout(
                    Position {
                        bounds: Bounds::new(avail_w, bar_h, bm.preferred.z),
                        affine: Matrix4::identity(),
                    },
                    ctx,
                );
            }
            CHILD_PANEL => {
                let rem_h = (avail_h - bar_h).max(0.0);
                let inner = self
                    .panel_padding
                    .deflate_bounds(Bounds::new(avail_w, rem_h, bounds.z));
                let affine = Matrix4::new_translation(&Vector3::new(
                    self.panel_padding.left(),
                    bar_h + self.panel_padding.top(),
                    0.0,
                ));
                child.layout(
                    Position {
                        bounds: inner,
                        affine,
                    },
                    ctx,
                );
            }
            _ => {}
        });
        LayoutEffect::Unchanged
    }

    fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
        Draw::default()
    }
}

struct TabPanelSlot {
    index: usize,
    content: Box<dyn AnyView>,
}

impl View for TabPanelSlot {
    type ChildData = ();

    fn key(&self) -> Option<u64> {
        Some(self.index as u64)
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        TabPanelSlotWidget
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(self.content.as_ref());
    }
}

struct TabPanelSlotWidget;

impl Widget for TabPanelSlotWidget {
    type V = TabPanelSlot;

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

struct TabHeader {
    label: Text,
    disabled: bool,
}

struct TabBar {
    tabs: Vec<TabHeader>,
    selected: usize,
    style: TabsStyle,
    on_change: Option<SharedCallback<usize>>,
}

impl TabBar {
    #[must_use]
    fn active_index(&self) -> Option<usize> {
        (!self.tabs.is_empty()).then(|| self.selected.min(self.tabs.len() - 1))
    }

    #[must_use]
    fn resolved_label_style(&self, active: bool, disabled: bool) -> TextStyle {
        if disabled {
            self.style
                .text_style
                .clone()
                .color(self.style.disabled_text_color)
        } else if active {
            self.style
                .text_style
                .clone()
                .color(self.style.active_text_color)
        } else {
            self.style.text_style.clone()
        }
    }

    fn restyle_tab(&mut self, index: usize, active: bool) {
        let Some(disabled) = self.tabs.get(index).map(|tab| tab.disabled) else {
            return;
        };
        let style = self.resolved_label_style(active, disabled);
        if let Some(tab) = self.tabs.get_mut(index) {
            let prev = std::mem::replace(&mut tab.label, Text::new(""));
            tab.label = prev.style(style);
        }
    }

    fn push_tab(&mut self, index: usize, label: String, disabled: bool) {
        let prev_active = self.active_index();
        let text = Text::new(label)
            .wrap(TextWrap::NoWrap)
            .key(index as u64);
        self.tabs.push(TabHeader {
            label: text,
            disabled,
        });
        let new_active = self.active_index();
        if prev_active != new_active
            && let Some(prev_idx) = prev_active
        {
            self.restyle_tab(prev_idx, false);
        }
        self.restyle_tab(index, new_active == Some(index));
    }

    fn sync_label_styles(&mut self) {
        let active = self.active_index();
        for index in 0..self.tabs.len() {
            self.restyle_tab(index, active == Some(index));
        }
    }
}

impl View for TabBar {
    type ChildData = usize;

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        TabBarWidget {
            tab_disabled: self.tabs.iter().map(|t| t.disabled).collect(),
            selected: self.active_index(),
            style: self.style.clone(),
            on_change: self.on_change.clone(),
            tab_rects: Vec::new(),
            hovered_tab: None,
            pressed_tab: None,
            pointer_inside_pressed: false,
            focus_presence: Presence::None,
            focus_reason: None,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, Self::ChildData>) {
        for (index, tab) in self.tabs.iter().enumerate() {
            children.child_with(&tab.label, index);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct TabRect {
    x: f32,
    width: f32,
    height: f32,
}

impl TabRect {
    #[inline]
    #[must_use]
    fn contains(self, pos: [f32; 2]) -> bool {
        let [x, y] = pos;
        x.is_finite()
            && y.is_finite()
            && x >= self.x
            && x <= self.x + self.width
            && y >= 0.0
            && y <= self.height
    }
}

struct TabBarWidget {
    tab_disabled: Vec<bool>,
    selected: Option<usize>,
    style: TabsStyle,
    on_change: Option<SharedCallback<usize>>,
    tab_rects: Vec<TabRect>,
    hovered_tab: Option<usize>,
    pressed_tab: Option<usize>,
    pointer_inside_pressed: bool,
    focus_presence: Presence,
    focus_reason: Option<FocusReason>,
}

impl TabBarWidget {
    #[inline]
    #[must_use]
    fn gap(&self) -> f32 {
        sanitize_non_negative(self.style.tab_gap)
    }

    #[inline]
    #[must_use]
    fn has_enabled_tab(&self) -> bool {
        self.tab_disabled.iter().any(|&disabled| !disabled)
    }

    #[inline]
    #[must_use]
    fn is_enabled(&self, index: usize) -> bool {
        self.tab_disabled.get(index).is_some_and(|&disabled| !disabled)
    }

    #[inline]
    #[must_use]
    fn focus_visible(&self) -> bool {
        self.has_enabled_tab()
            && self.focus_presence.is_direct()
            && matches!(self.focus_reason, Some(FocusReason::Keyboard))
    }

    #[inline]
    #[must_use]
    fn current_capture(&self) -> PointerCapture {
        if self.pressed_tab.is_some() {
            PointerCapture::Shared
        } else {
            PointerCapture::None
        }
    }

    #[must_use]
    fn tab_at(&self, pos: [f32; 2]) -> Option<usize> {
        self.tab_rects.iter().position(|rect| rect.contains(pos))
    }

    #[must_use]
    fn enabled_tab_at(&self, ray: MouseRay) -> Option<usize> {
        let pos = ray.intersect_xy()?;
        let idx = self.tab_at(pos)?;
        self.is_enabled(idx).then_some(idx)
    }

    #[must_use]
    fn first_enabled(&self) -> Option<usize> {
        self.tab_disabled.iter().position(|&disabled| !disabled)
    }

    #[must_use]
    fn last_enabled(&self) -> Option<usize> {
        self.tab_disabled.iter().rposition(|&disabled| !disabled)
    }

    #[must_use]
    fn next_enabled(&self, from: usize) -> Option<usize> {
        let len = self.tab_disabled.len();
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
        let len = self.tab_disabled.len();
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

    fn handle_mouse(&mut self, event: &DeviceEvent, mouse_event: Option<MouseInput>) -> InputEffect {
        let prev_hover = self.hovered_tab;
        let prev_pressed = self.pressed_tab;
        let prev_inside = self.pointer_inside_pressed;

        match mouse_event {
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(_),
                button: MouseLogicalButton::Primary,
            }) => {
                let Some(idx) = event.mouse_ray().and_then(|ray| self.enabled_tab_at(ray)) else {
                    return InputEffect::default();
                };
                self.hovered_tab = Some(idx);
                self.pressed_tab = Some(idx);
                self.pointer_inside_pressed = true;
                InputEffect {
                    dirty: self.visual_dirty(prev_hover, prev_pressed, prev_inside),
                    propagation: Propagation::Stop,
                    capture: PointerCapture::Shared,
                }
            }
            Some(MouseInput::Click {
                click_state: ElementState::LongPressed(_),
                button: MouseLogicalButton::Primary,
            }) => {
                if self.pressed_tab.is_none() {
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
                let Some(pressed) = self.pressed_tab.take() else {
                    return InputEffect::default();
                };
                self.pointer_inside_pressed = false;
                let hit = event.mouse_ray().and_then(|ray| self.enabled_tab_at(ray));
                self.hovered_tab = hit;
                let dirty = self.visual_dirty(prev_hover, prev_pressed, prev_inside);
                if hit == Some(pressed)
                    && self.selected != Some(pressed)
                    && let Some(cb) = &self.on_change
                {
                    cb(pressed);
                }
                InputEffect {
                    dirty,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            None | Some(MouseInput::Moved { .. }) => {
                let hit = event.mouse_ray().and_then(|ray| self.enabled_tab_at(ray));
                self.hovered_tab = hit;
                if let Some(pressed) = self.pressed_tab {
                    self.pointer_inside_pressed = hit == Some(pressed);
                }
                InputEffect {
                    dirty: self.visual_dirty(prev_hover, prev_pressed, prev_inside),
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
        if !self.has_enabled_tab() || !self.focus_presence.is_direct() {
            return InputEffect::default();
        }
        if !matches!(key.state(), ElementState::Pressed(_)) {
            return InputEffect::default();
        }
        if key.ctrl_held() || key.alt_held() || key.super_held() {
            return InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Continue,
                capture: self.current_capture(),
            };
        }

        let current = self.selected.unwrap_or(0);
        let next = match key.logical_key() {
            Key::Named(NamedKey::ArrowLeft) => self.prev_enabled(current),
            Key::Named(NamedKey::ArrowRight) => self.next_enabled(current),
            Key::Named(NamedKey::Home) => self.first_enabled(),
            Key::Named(NamedKey::End) => self.last_enabled(),
            _ => {
                return InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Continue,
                    capture: self.current_capture(),
                };
            }
        };

        if let Some(target) = next
            && self.selected != Some(target)
            && let Some(cb) = &self.on_change
        {
            cb(target);
        }

        InputEffect {
            dirty: Dirty::empty(),
            propagation: Propagation::Stop,
            capture: self.current_capture(),
        }
    }

    #[inline]
    fn visual_dirty(
        &self,
        prev_hover: Option<usize>,
        prev_pressed: Option<usize>,
        prev_inside: bool,
    ) -> Dirty {
        if self.hovered_tab != prev_hover
            || self.pressed_tab != prev_pressed
            || self.pointer_inside_pressed != prev_inside
        {
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }
}

impl Widget for TabBarWidget {
    type V = TabBar;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let next_disabled: Vec<bool> = view.tabs.iter().map(|t| t.disabled).collect();
        let next_selected = view.active_index();

        let layout_changed = self.style.tab_padding != view.style.tab_padding
            || sanitize_non_negative(self.style.tab_gap)
                != sanitize_non_negative(view.style.tab_gap)
            || self.tab_disabled.len() != next_disabled.len();
        let render_changed = self.selected != next_selected
            || self.tab_disabled != next_disabled
            || self.style != view.style;

        self.tab_disabled = next_disabled;
        self.selected = next_selected;
        self.style = view.style.clone();
        self.on_change = view.on_change.clone();

        if let Some(pressed) = self.pressed_tab
            && !self.is_enabled(pressed)
        {
            self.pressed_tab = None;
            self.pointer_inside_pressed = false;
        }
        if let Some(hovered) = self.hovered_tab
            && !self.is_enabled(hovered)
        {
            self.hovered_tab = None;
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
        let prev_hover = self.hovered_tab;
        let prev_pressed = self.pressed_tab;
        let prev_inside = self.pointer_inside_pressed;
        let prev_focus = self.focus_visible();

        match event {
            WidgetEvent::HoverChanged(presence) => {
                if !presence.is_direct() {
                    self.hovered_tab = None;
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
            }
            WidgetEvent::CaptureLost => {
                self.pressed_tab = None;
                self.pointer_inside_pressed = false;
            }
        }

        let mut dirty = self.visual_dirty(prev_hover, prev_pressed, prev_inside);
        if self.focus_visible() != prev_focus {
            dirty |= Dirty::RENDER;
        }
        dirty
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::OPAQUE
    }

    fn focus_policy(&self) -> FocusPolicy {
        if self.has_enabled_tab() {
            FocusPolicy::TabStop
        } else {
            FocusPolicy::None
        }
    }

    fn cursor(&self, _bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> Option<CursorIcon> {
        self.enabled_tab_at(ray).map(|_| CursorIcon::Pointer)
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> bool {
        has_positive_xy(bounds)
            && bounds.z >= 0.0
            && ray
                .intersect_xy()
                .is_some_and(|[x, y]| (0.0..=bounds.x).contains(&x) && (0.0..=bounds.y).contains(&y))
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, usize>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        if children.is_empty() {
            return Measured::exact(Bounds::default());
        }

        let pad = self.style.tab_padding;
        let gap = self.gap();
        let cy_max = sanitize_limit(constraints.y[1]);
        let label_y_max = if cy_max.is_finite() {
            (cy_max - pad.vertical()).max(0.0)
        } else {
            Constraints::UNBOUNDED
        };
        let label_constraints = Constraints::new(
            [0.0, Constraints::UNBOUNDED],
            [0.0, label_y_max],
            constraints.z,
        );

        let mut count: usize = 0;
        let mut total_min_x = 0.0_f32;
        let mut total_pref_x = 0.0_f32;
        let mut max_label_h = 0.0_f32;
        let mut max_z = 0.0_f32;

        children.for_each(|_, mut child| {
            let m = child.measure(label_constraints, ctx);
            if count > 0 {
                total_min_x += gap;
                total_pref_x += gap;
            }
            total_min_x += m.min.x + pad.horizontal();
            total_pref_x += m.preferred.x + pad.horizontal();
            max_label_h = max_label_h.max(m.preferred.y);
            max_z = max_z.max(m.preferred.z);
            count += 1;
        });

        let bar_h = (max_label_h + pad.vertical())
            .max(sanitize_non_negative(self.style.indicator_height));
        sanitize_measured(
            Bounds::new(total_min_x, bar_h, max_z),
            Bounds::new(total_pref_x, bar_h, max_z),
            Bounds::new(Constraints::UNBOUNDED, bar_h, max_z),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, usize>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let pad = self.style.tab_padding;
        let gap = self.gap();
        let avail_w = bounds.x.max(0.0);
        let avail_h = bounds.y.max(0.0);
        let inner_h = (avail_h - pad.vertical()).max(0.0);
        let label_constraints = Constraints::new(
            [0.0, Constraints::UNBOUNDED],
            [0.0, inner_h],
            [0.0, bounds.z.max(0.0)],
        );

        let mut label_sizes: Vec<Measured> = Vec::with_capacity(children.len());
        children.for_each(|_, mut child| {
            label_sizes.push(child.measure(label_constraints, ctx));
        });

        let count = label_sizes.len();
        let total_gaps = if count > 1 {
            gap * (count - 1) as f32
        } else {
            0.0
        };
        let total_pref: f32 = label_sizes
            .iter()
            .map(|m| m.preferred.x + pad.horizontal())
            .sum();
        let scale = if total_pref > 0.0 && total_pref + total_gaps > avail_w {
            ((avail_w - total_gaps).max(0.0) / total_pref).clamp(0.0, 1.0)
        } else {
            1.0
        };

        let mut next_rects = Vec::with_capacity(count);
        let mut cursor_x = 0.0_f32;
        let mut idx = 0_usize;

        children.for_each(|_, mut child| {
            let Some(m) = label_sizes.get(idx).copied() else {
                return;
            };
            let tab_w = ((m.preferred.x + pad.horizontal()) * scale).max(0.0);
            next_rects.push(TabRect {
                x: cursor_x,
                width: tab_w,
                height: avail_h,
            });

            let label_avail_w = (tab_w - pad.horizontal()).max(0.0);
            let lw = resolve_axis_fit(label_avail_w, m.min.x, m.max.x);
            let lh = resolve_axis_fit(inner_h, m.min.y, m.max.y);
            let lx = cursor_x + pad.left() + ((label_avail_w - lw) * 0.5).max(0.0);
            let ly = ((avail_h - lh) * 0.5).max(0.0);

            child.layout(
                Position {
                    bounds: Bounds::new(lw, lh, m.preferred.z),
                    affine: Matrix4::new_translation(&Vector3::new(lx, ly, 0.0)),
                },
                ctx,
            );

            cursor_x += tab_w + gap;
            idx += 1;
        });

        if self.tab_rects != next_rects {
            self.tab_rects = next_rects;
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

        if !self.style.bar_bg.is_transparent() {
            let bg = ShapeStyle::rect().fill(self.style.bar_bg);
            paint_visual_at(&bg, bounds, [0.0, 0.0], ctx, &mut draw);
        }

        if !self.style.bar_border.is_transparent() && bounds.y >= TAB_BAR_HAIRLINE_HEIGHT {
            let border_y = (bounds.y - TAB_BAR_HAIRLINE_HEIGHT).max(0.0);
            let transform = Matrix4::new_translation(&Vector3::new(0.0, border_y, 0.0))
                * Matrix4::new_nonuniform_scaling(&Vector3::new(
                    bounds.x,
                    TAB_BAR_HAIRLINE_HEIGHT,
                    1.0,
                ));
            draw.color.push(Paint {
                mesh: unit_quad(),
                texture: solid_texture(self.style.bar_border, ctx),
                transform,
                opacity: 1.0,
                mask: None,
                reads_backdrop: false,
            });
        }

        let focus_visible = self.focus_visible();
        let indicator_h = sanitize_non_negative(self.style.indicator_height).min(bounds.y);

        for (index, rect) in self.tab_rects.iter().enumerate() {
            if rect.width <= 0.0 || rect.height <= 0.0 {
                continue;
            }
            let disabled = !self.is_enabled(index);
            let is_active = self.selected == Some(index);
            let is_hovered = !disabled && self.hovered_tab == Some(index);

            if is_hovered && !self.style.hover_bg.is_transparent() {
                let hover_h = (rect.height - TAB_BAR_HAIRLINE_HEIGHT).max(0.0);
                if hover_h > 0.0 {
                    let hover_shape = ShapeStyle::rounded_corners(CornerRadius::new(
                        TAB_HOVER_TOP_RADIUS,
                        TAB_HOVER_TOP_RADIUS,
                        0.0,
                        0.0,
                    ))
                    .fill(self.style.hover_bg);
                    paint_visual_at(
                        &hover_shape,
                        Bounds::xy(rect.width, hover_h),
                        [rect.x, 0.0],
                        ctx,
                        &mut draw,
                    );
                }
            }

            if is_active && indicator_h > 0.0 && !self.style.indicator_color.is_transparent() {
                let ind_y = (rect.height - indicator_h).max(0.0);
                let transform = Matrix4::new_translation(&Vector3::new(rect.x, ind_y, 0.0))
                    * Matrix4::new_nonuniform_scaling(&Vector3::new(rect.width, indicator_h, 1.0));
                draw.color.push(Paint {
                    mesh: unit_quad(),
                    texture: solid_texture(self.style.indicator_color, ctx),
                    transform,
                    opacity: 1.0,
                    mask: None,
                    reads_backdrop: false,
                });
            }

            if is_active && focus_visible && !self.style.focus_ring_color.is_transparent() {
                let ring = ShapeStyle::rounded(TAB_FOCUS_RING_RADIUS)
                    .stroke(FOCUS_RING_WIDTH, self.style.focus_ring_color);
                paint_visual_at(
                    &ring,
                    Bounds::xy(rect.width, rect.height),
                    [rect.x, 0.0],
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
    use std::marker::PhantomData;
    use std::sync::atomic::{AtomicUsize, Ordering};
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

    #[derive(Clone)]
    struct FixedPanel {
        size: Bounds,
        builds: Arc<AtomicUsize>,
    }

    impl View for FixedPanel {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            self.builds.fetch_add(1, Ordering::SeqCst);
            self.clone()
        }
    }

    impl Widget for FixedPanel {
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

    fn press_key(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        code: Code,
        logical: Key,
        env: FrameEnv,
        services: &mut Services,
    ) -> InputEffect {
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
                physical_key: code,
                logical_key: logical,
                text: None,
                location: Location::Standard,
                state: ElementState::Pressed(0),
                repeat: false,
                snapshot: KeyboardState::default(),
            })))
            .expect("key event");
        input::input(tree, &ev, env, services)
    }

    #[test]
    fn tabs_style_metadata_and_empty_tabs_behave_cleanly() {
        let dark = TabsStyle::from_palette(&ControlPalette::dark());
        let light = TabsStyle::from_palette(&ControlPalette::light());
        assert_eq!(TabsStyle::default(), dark);
        assert_ne!(dark.bar_bg, light.bar_bg);
        assert_eq!(dark.tab_padding, EdgeInsets::symmetric(14.0, 8.0));
        assert_eq!(dark.tab_gap, 4.0);
        assert_eq!(dark.panel_padding, EdgeInsets::all(12.0));
        assert_eq!(dark.indicator_height, 2.0);

        let item = TabItem::new("First", Text::new("Body")).disabled(true);
        assert_eq!(item.label, "First");
        assert!(item.disabled);
        assert!(format!("{item:?}").contains("TabItem"));

        let empty = Tabs::new(0)
            .palette(&ControlPalette::light())
            .key(9)
            .label("empty-tabs");
        assert_eq!(View::key(&empty), Some(9));
        assert_eq!(View::label(&empty), Some("empty-tabs"));
        assert!(format!("{empty:?}").contains("Tabs"));

        let (mut tree, mut services, env) = setup_tree(&empty, Bounds::xy(300.0, 200.0));
        let scene = render::render(&mut tree, env, &mut services).expect("render empty");
        assert!(scene.phases[0].objects.is_empty());
    }

    #[test]
    fn tabs_pointer_clicks_disabled_tabs_and_keyed_panel_remount() {
        let emitted = Arc::new(Mutex::new(Vec::<usize>::new()));
        let builds_a = Arc::new(AtomicUsize::new(0));
        let builds_b = Arc::new(AtomicUsize::new(0));
        let builds_c = Arc::new(AtomicUsize::new(0));

        let make = |selected: usize| {
            let emitted_c = Arc::clone(&emitted);
            let style = TabsStyle {
                tab_padding: EdgeInsets::symmetric(30.0, 8.0),
                tab_gap: 0.0,
                ..TabsStyle::default()
            };
            Tabs::new(selected)
                .style(style)
                .tab(
                    "A",
                    FixedPanel {
                        size: Bounds::xy(200.0, 60.0),
                        builds: Arc::clone(&builds_a),
                    },
                )
                .tab_item(
                    TabItem::new(
                        "B",
                        FixedPanel {
                            size: Bounds::xy(200.0, 60.0),
                            builds: Arc::clone(&builds_b),
                        },
                    )
                    .disabled(true),
                )
                .tab(
                    "C",
                    FixedPanel {
                        size: Bounds::xy(200.0, 90.0),
                        builds: Arc::clone(&builds_c),
                    },
                )
                .on_change(move |idx| emitted_c.lock().expect("lock").push(idx))
        };

        let (mut tree, mut services, env) = setup_tree(&make(0), Bounds::xy(360.0, 200.0));
        assert_eq!(builds_a.load(Ordering::SeqCst), 1);
        assert_eq!(builds_b.load(Ordering::SeqCst), 0);
        assert_eq!(builds_c.load(Ordering::SeqCst), 0);

        let mut device = DeviceEventState::default();

        // Clicking active tab 0 emits nothing.
        click_at(&mut device, &mut tree, [30.0, 14.0], env, &mut services);
        assert!(emitted.lock().expect("lock").is_empty());

        // Clicking disabled middle tab emits nothing and cursor is Default.
        click_at(&mut device, &mut tree, [100.0, 14.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Default);
        assert!(emitted.lock().expect("lock").is_empty());

        // Clicking enabled third tab emits index 2 and shows Pointer cursor.
        click_at(&mut device, &mut tree, [170.0, 14.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Pointer);
        assert_eq!(*emitted.lock().expect("lock"), vec![2]);

        // Switching controlled selected to 2 mounts panel C cleanly (even though same View type).
        tree.update(&make(2), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(360.0, 200.0), env, &mut services);
        assert_eq!(builds_a.load(Ordering::SeqCst), 1);
        assert_eq!(builds_c.load(Ordering::SeqCst), 1);

        // Switching back to 0 remounts panel A (proving clean unmount/remount by tab index key).
        tree.update(&make(0), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(360.0, 200.0), env, &mut services);
        assert_eq!(builds_a.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn tabs_keyboard_nav_skips_disabled_and_guards_command_modifiers() {
        let emitted = Arc::new(Mutex::new(Vec::<usize>::new()));

        let make = |selected: usize| {
            let emitted_c = Arc::clone(&emitted);
            Tabs::new(selected)
                .tab("Alpha", Text::new("Panel A"))
                .tab_item(TabItem::new("Beta", Text::new("Panel B")).disabled(true))
                .tab("Gamma", Text::new("Panel C"))
                .tab("Delta", Text::new("Panel D"))
                .on_change(move |idx| emitted_c.lock().expect("lock").push(idx))
        };

        let (mut tree, mut services, env) = setup_tree(&make(0), Bounds::xy(400.0, 160.0));
        let mut device = DeviceEventState::default();

        // Tab focuses the tab bar with FocusReason::Keyboard (rendering focus ring).
        let scene_unfocused = render::render(&mut tree, env, &mut services).expect("render");
        let _ = press_key(
            &mut device,
            &mut tree,
            Code::Tab,
            Key::Named(NamedKey::Tab),
            env,
            &mut services,
        );
        let scene_focused = render::render(&mut tree, env, &mut services).expect("render");
        assert!(
            scene_focused.phases[0].objects.len() > scene_unfocused.phases[0].objects.len(),
            "keyboard focus should render a focus-visible ring on the active tab"
        );

        // ArrowRight from 0 skips disabled 1 -> emits 2.
        let eff = press_key(
            &mut device,
            &mut tree,
            Code::ArrowRight,
            Key::Named(NamedKey::ArrowRight),
            env,
            &mut services,
        );
        assert_eq!(eff.propagation, Propagation::Stop);
        tree.update(&make(2), env, &mut services);

        // End jumps to 3.
        let _ = press_key(
            &mut device,
            &mut tree,
            Code::End,
            Key::Named(NamedKey::End),
            env,
            &mut services,
        );
        tree.update(&make(3), env, &mut services);

        // ArrowRight from 3 wraps to 0.
        let _ = press_key(
            &mut device,
            &mut tree,
            Code::ArrowRight,
            Key::Named(NamedKey::ArrowRight),
            env,
            &mut services,
        );
        tree.update(&make(0), env, &mut services);

        // ArrowLeft from 0 wraps to 3.
        let _ = press_key(
            &mut device,
            &mut tree,
            Code::ArrowLeft,
            Key::Named(NamedKey::ArrowLeft),
            env,
            &mut services,
        );
        tree.update(&make(3), env, &mut services);

        // Home jumps to 0.
        let _ = press_key(
            &mut device,
            &mut tree,
            Code::Home,
            Key::Named(NamedKey::Home),
            env,
            &mut services,
        );
        tree.update(&make(0), env, &mut services);

        assert_eq!(*emitted.lock().expect("lock"), vec![2, 3, 0, 3, 0]);

        // Alt+Home and Ctrl+ArrowRight must pass through without emitting on_change.
        let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            Modifiers::ALT,
        )));
        let alt_home = press_key(
            &mut device,
            &mut tree,
            Code::Home,
            Key::Named(NamedKey::Home),
            env,
            &mut services,
        );
        assert_eq!(alt_home.propagation, Propagation::Continue);

        let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            Modifiers::CONTROL,
        )));
        let ctrl_right = press_key(
            &mut device,
            &mut tree,
            Code::ArrowRight,
            Key::Named(NamedKey::ArrowRight),
            env,
            &mut services,
        );
        assert_eq!(ctrl_right.propagation, Propagation::Continue);
        assert_eq!(emitted.lock().expect("lock").len(), 5);
    }

    #[test]
    fn tabs_measure_reports_natural_height_without_inflating_under_finite_column() {
        use crate::layout::{Empty, LayoutExt, column};
        use crate::metrics::CrossAlign;

        let builds = Arc::new(AtomicUsize::new(0));
        let tabs = Tabs::new(0)
            .tab(
                "Overview",
                FixedPanel {
                    size: Bounds::xy(180.0, 70.0),
                    builds: Arc::clone(&builds),
                },
            )
            .tab("Details", Empty::new().sized_px(180.0, 200.0));

        let observed = Arc::new(Mutex::new(None));
        let probe = MeasureProbe {
            constraints: Constraints::from_max_bounds(Bounds::xy(400.0, 1000.0)),
            observed: Arc::clone(&observed),
            child: tabs,
        };

        let page = column()
            .cross_align(CrossAlign::Stretch)
            .child(probe)
            .child(Empty::new().sized_px(400.0, 500.0));

        let (_tree, _services, _env) = setup_tree(&page, Bounds::xy(400.0, 1000.0));
        let m = observed.lock().expect("probe lock").expect("measured");
        // Natural height = tab bar (~34px) + panel (70px) + panel padding (24px) << 1000px.
        assert!(m.preferred.y > 94.0 && m.preferred.y < 200.0);
    }
}
