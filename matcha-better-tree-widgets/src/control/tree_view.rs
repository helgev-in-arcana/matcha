//! Non-virtual hierarchical tree control ([`TreeView`], [`TreeNode`], and [`TreeViewStyle`]).
//!
//! `TreeView` is a leaf [`View`] backed by a private retained `Widget` for file, scene, and layer
//! hierarchies, usable standalone or inside a [`ScrollArea`](super::ScrollArea). Expansion and
//! selection state are strictly controlled by the caller (single source of truth), emitting
//! mutations through [`TreeView::on_toggle`] and [`TreeView::on_select`].

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, FocusReason, HitPolicy,
    InputEffect, LayoutEffect, Mask, MeasureChildren, MouseRay, Paint, PointerCapture, Presence,
    Propagation, View, Widget, WidgetEvent,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};
use nalgebra::{Matrix4, Vector3};
use render_interface::Vertex;

use crate::function::SharedCallback;
use crate::metrics::{EdgeInsets, sanitize_measured, sanitize_non_negative};
use crate::model::resources::{
    has_positive_xy, mesh_from_triangles, solid_mask_source, solid_texture,
};
use crate::model::text::{TextContent, build_text_paint};
use crate::model::{
    Color, CornerRadius, ShapeStyle, TextAlign, TextEngine, TextStyle, TextWrap, Visual,
};

use super::style::{ControlPalette, FOCUS_RING_WIDTH, control_text_style, paint_visual_at};

const ROW_HORIZONTAL_PAD: f32 = 6.0;
const CHEVRON_LABEL_GAP: f32 = 6.0;
const CHEVRON_HIT_SLOP: f32 = 3.0;
const GUIDE_LINE_WIDTH: f32 = 1.0;
const MIN_CONTENT_WIDTH: f32 = 80.0;
const DEFAULT_PREFERRED_CONTENT_WIDTH: f32 = 220.0;

/// Hierarchical item displayed inside a [`TreeView`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeNode {
    /// Caller-assigned unique identifier used for controlled expansion and selection.
    pub id: u64,
    /// Display text rendered for this node.
    pub label: String,
    /// Ordered child nodes (non-empty nodes render a disclosure chevron as branches).
    pub children: Vec<TreeNode>,
    /// When `true`, the row is rendered muted and skipped by pointer and keyboard interaction.
    pub disabled: bool,
}

impl TreeNode {
    /// Creates a leaf [`TreeNode`] with no children.
    #[must_use]
    pub fn leaf(id: u64, label: impl Into<String>) -> Self {
        Self {
            id,
            label: label.into(),
            children: Vec::new(),
            disabled: false,
        }
    }

    /// Creates a branch [`TreeNode`] with the given `children`.
    #[must_use]
    pub fn branch(
        id: u64,
        label: impl Into<String>,
        children: impl Into<Vec<TreeNode>>,
    ) -> Self {
        Self {
            id,
            label: label.into(),
            children: children.into(),
            disabled: false,
        }
    }

    /// Appends a child [`TreeNode`] to this node.
    #[must_use]
    pub fn child(mut self, child: TreeNode) -> Self {
        self.children.push(child);
        self
    }

    /// Marks this node as disabled or enabled.
    #[must_use]
    pub const fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    /// Returns `true` when this node has one or more children.
    #[must_use]
    pub fn is_branch(&self) -> bool {
        !self.children.is_empty()
    }
}

/// Visual and dimensional styling descriptor for [`TreeView`].
#[derive(Debug, Clone, PartialEq)]
pub struct TreeViewStyle {
    /// Outer container background fill color.
    pub background: Color,
    /// Outer container border width in logical pixels (default `1.0`).
    pub border_width: f32,
    /// Outer container border color at rest.
    pub border_color: Color,
    /// Outer container corner radii (default `8.0` uniform).
    pub radius: CornerRadius,
    /// Inner container padding surrounding the visible rows (default `6.0` uniform).
    pub padding: EdgeInsets,
    /// Fixed height of each visible tree row in logical pixels (default `28.0`).
    pub row_height: f32,
    /// Horizontal indentation per nesting depth level in logical pixels (default `18.0`).
    pub indent: f32,
    /// Width and height of the branch disclosure chevron box in logical pixels (default `14.0`).
    pub chevron_size: f32,
    /// Corner radii applied to hovered and selected row highlights (default `5.0` uniform).
    pub row_radius: CornerRadius,
    /// Background color of a hovered enabled row.
    pub row_hover_bg: Color,
    /// Background color of the selected row.
    pub row_selected_bg: Color,
    /// Stroke color of branch disclosure chevrons at rest.
    pub chevron_color: Color,
    /// Color of vertical indentation guide lines when [`TreeView::show_guides`] is enabled.
    pub guide_line_color: Color,
    /// Typography used for enabled, unselected row labels.
    pub text_style: TextStyle,
    /// Foreground color used for the selected row's label and chevron.
    pub selected_text_color: Color,
    /// Foreground color used for disabled rows' labels and chevrons.
    pub disabled_text_color: Color,
    /// Keyboard focus-visible outer ring color.
    pub focus_ring_color: Color,
}

impl TreeViewStyle {
    /// Derives a [`TreeViewStyle`] from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            background: palette.surface_subtle,
            border_width: 1.0,
            border_color: palette.border,
            radius: CornerRadius::all(8.0),
            padding: EdgeInsets::all(6.0),
            row_height: 28.0,
            indent: 18.0,
            chevron_size: 14.0,
            row_radius: CornerRadius::all(5.0),
            row_hover_bg: palette.surface_hover,
            row_selected_bg: palette.accent,
            chevron_color: palette.text_muted,
            guide_line_color: palette.border,
            text_style: control_text_style(palette.text),
            selected_text_color: palette.text_on_accent,
            disabled_text_color: palette.disabled_fg,
            focus_ring_color: palette.focus_ring,
        }
    }
}

impl Default for TreeViewStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::default())
    }
}

/// Interactive non-virtual hierarchical tree leaf [`View`].
///
/// Reports the natural height of all currently visible (expanded) rows so it composes cleanly
/// inside a [`ScrollArea`](super::ScrollArea) without clamping or stretching vertically.
#[derive(Clone)]
pub struct TreeView {
    roots: Vec<TreeNode>,
    expanded: BTreeSet<u64>,
    selected: Option<u64>,
    show_guides: bool,
    style: Option<TreeViewStyle>,
    on_toggle: Option<SharedCallback<(u64, bool)>>,
    on_select: Option<SharedCallback<u64>>,
    key: Option<u64>,
    label: Option<String>,
}

impl fmt::Debug for TreeView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TreeView")
            .field("root_count", &self.roots.len())
            .field("expanded", &self.expanded)
            .field("selected", &self.selected)
            .field("show_guides", &self.show_guides)
            .field("style", &self.style)
            .field("has_on_toggle", &self.on_toggle.is_some())
            .field("has_on_select", &self.on_select.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish()
    }
}

impl TreeView {
    /// Creates a `TreeView` displaying `roots`.
    ///
    /// Defaults to all branches collapsed, no selection, `show_guides = true`, and
    /// [`TreeViewStyle::default`].
    #[must_use]
    pub fn new(roots: impl Into<Vec<TreeNode>>) -> Self {
        Self {
            roots: roots.into(),
            expanded: BTreeSet::new(),
            selected: None,
            show_guides: true,
            style: None,
            on_toggle: None,
            on_select: None,
            key: None,
            label: None,
        }
    }

    /// Sets the controlled collection of expanded branch node IDs.
    #[must_use]
    pub fn expanded(mut self, expanded: impl IntoIterator<Item = u64>) -> Self {
        self.expanded = expanded.into_iter().collect();
        self
    }

    /// Sets the controlled selected node ID.
    #[must_use]
    pub const fn selected(mut self, selected: Option<u64>) -> Self {
        self.selected = selected;
        self
    }

    /// Shows or hides subtle vertical indentation guide lines for nested rows (default `true`).
    #[must_use]
    pub const fn show_guides(mut self, show_guides: bool) -> Self {
        self.show_guides = show_guides;
        self
    }

    /// Replaces the [`TreeViewStyle`].
    #[must_use]
    pub fn style(mut self, style: TreeViewStyle) -> Self {
        self.style = Some(style);
        self
    }

    /// Derives the [`TreeViewStyle`] from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(TreeViewStyle::from_palette(palette))
    }

    /// Registers a callback invoked with `(node_id, next_expanded)` when a branch is expanded
    /// or collapsed via chevron click, double-click, or keyboard (`ArrowLeft`/`ArrowRight`/`Enter`/`Space`).
    #[must_use]
    pub fn on_toggle(
        mut self,
        callback: impl Fn(u64, bool) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_toggle = Some(Arc::new(move |(id, next)| callback(id, next)));
        self
    }

    /// Registers a callback invoked with `node_id` when a node is selected via click or keyboard.
    #[must_use]
    pub fn on_select(mut self, callback: impl Fn(u64) + utils::MaybeSendSync + 'static) -> Self {
        self.on_select = Some(Arc::new(callback));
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

impl View for TreeView {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        let flat_rows = flatten_visible_nodes(&self.roots, &self.expanded);
        TreeViewWidget {
            roots: self.roots.clone(),
            expanded: self.expanded.clone(),
            flat_rows,
            selected: self.selected,
            show_guides: self.show_guides,
            style: self.style.clone(),
            on_toggle: self.on_toggle.clone(),
            on_select: self.on_select.clone(),
            hovered_row: None,
            last_body_click: None,
            focus_presence: Presence::None,
            focus_reason: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FlatRow {
    id: u64,
    label: String,
    depth: usize,
    parent_id: Option<u64>,
    is_branch: bool,
    is_expanded: bool,
    disabled: bool,
    first_enabled_child: Option<u64>,
}

fn flatten_visible_nodes(roots: &[TreeNode], expanded: &BTreeSet<u64>) -> Vec<FlatRow> {
    let mut out = Vec::new();
    flatten_slice(roots, 0, None, expanded, &mut out);
    out
}

fn flatten_slice(
    nodes: &[TreeNode],
    depth: usize,
    parent_id: Option<u64>,
    expanded: &BTreeSet<u64>,
    out: &mut Vec<FlatRow>,
) {
    for node in nodes {
        let is_branch = !node.children.is_empty();
        let is_expanded = is_branch && expanded.contains(&node.id);
        let first_enabled_child = if is_branch {
            node.children.iter().find(|c| !c.disabled).map(|c| c.id)
        } else {
            None
        };
        out.push(FlatRow {
            id: node.id,
            label: node.label.clone(),
            depth,
            parent_id,
            is_branch,
            is_expanded,
            disabled: node.disabled,
            first_enabled_child,
        });
        if is_expanded {
            flatten_slice(&node.children, depth + 1, Some(node.id), expanded, out);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TreeRowHit {
    Chevron(usize),
    Body(usize),
}

struct TreeViewWidget {
    roots: Vec<TreeNode>,
    expanded: BTreeSet<u64>,
    flat_rows: Vec<FlatRow>,
    selected: Option<u64>,
    show_guides: bool,
    style: Option<TreeViewStyle>,
    on_toggle: Option<SharedCallback<(u64, bool)>>,
    on_select: Option<SharedCallback<u64>>,
    hovered_row: Option<usize>,
    last_body_click: Option<(u64, u32)>,
    focus_presence: Presence,
    focus_reason: Option<FocusReason>,
}

const DEFAULT_BORDER_WIDTH: f32 = 1.0;
const DEFAULT_ROW_HEIGHT: f32 = 28.0;
const DEFAULT_INDENT: f32 = 18.0;
const DEFAULT_CHEVRON_SIZE: f32 = 14.0;

#[inline]
#[must_use]
fn style_border_width(style: Option<&TreeViewStyle>) -> f32 {
    sanitize_non_negative(style.map_or(DEFAULT_BORDER_WIDTH, |s| s.border_width))
}

#[inline]
#[must_use]
fn style_padding(style: Option<&TreeViewStyle>) -> EdgeInsets {
    style.map_or_else(|| EdgeInsets::all(6.0), |s| s.padding)
}

#[inline]
#[must_use]
fn style_row_height(style: Option<&TreeViewStyle>) -> f32 {
    sanitize_non_negative(style.map_or(DEFAULT_ROW_HEIGHT, |s| s.row_height))
}

#[inline]
#[must_use]
fn style_indent(style: Option<&TreeViewStyle>) -> f32 {
    sanitize_non_negative(style.map_or(DEFAULT_INDENT, |s| s.indent))
}

#[inline]
#[must_use]
fn style_chevron_size(style: Option<&TreeViewStyle>) -> f32 {
    sanitize_non_negative(style.map_or(DEFAULT_CHEVRON_SIZE, |s| s.chevron_size))
}

impl TreeViewWidget {
    #[inline]
    #[must_use]
    fn border_width(&self) -> f32 {
        style_border_width(self.style.as_ref())
    }

    #[inline]
    #[must_use]
    fn padding(&self) -> EdgeInsets {
        style_padding(self.style.as_ref())
    }

    #[inline]
    #[must_use]
    fn row_height(&self) -> f32 {
        style_row_height(self.style.as_ref())
    }

    #[inline]
    #[must_use]
    fn indent(&self) -> f32 {
        style_indent(self.style.as_ref())
    }

    #[inline]
    #[must_use]
    fn chevron_size(&self) -> f32 {
        style_chevron_size(self.style.as_ref())
    }

    #[inline]
    #[must_use]
    fn focus_visible(&self) -> bool {
        self.focus_presence.is_direct() && matches!(self.focus_reason, Some(FocusReason::Keyboard))
    }

    #[inline]
    #[must_use]
    fn row_content_origin_x(&self) -> f32 {
        self.border_width() + self.padding().left()
    }

    #[inline]
    #[must_use]
    fn row_content_origin_y(&self) -> f32 {
        self.border_width() + self.padding().top()
    }

    #[must_use]
    fn hit_row(&self, bounds: Bounds, point: [f32; 2]) -> Option<TreeRowHit> {
        if !has_positive_xy(bounds) {
            return None;
        }
        let [x, y] = point;
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let border = self.border_width();
        let x0 = self.row_content_origin_x();
        let x1 = (bounds.x - border - self.padding().right()).max(x0);
        if x < x0 || x > x1 {
            return None;
        }

        let y0 = self.row_content_origin_y();
        let row_h = self.row_height();
        if row_h <= 0.0 || y < y0 {
            return None;
        }
        let row_idx = ((y - y0) / row_h).floor() as usize;
        let row = self.flat_rows.get(row_idx)?;
        if y > y0 + (self.flat_rows.len() as f32) * row_h || y > bounds.y - border {
            return None;
        }

        if row.is_branch {
            let chevron_x = x0 + ROW_HORIZONTAL_PAD + (row.depth as f32) * self.indent();
            let chev_left = (chevron_x - CHEVRON_HIT_SLOP).max(x0);
            let chev_right = chevron_x + self.chevron_size() + CHEVRON_HIT_SLOP;
            if x >= chev_left && x <= chev_right {
                return Some(TreeRowHit::Chevron(row_idx));
            }
        }
        Some(TreeRowHit::Body(row_idx))
    }

    fn find_enabled_ancestor(&self, start_parent: Option<u64>) -> Option<u64> {
        let mut cursor = start_parent;
        while let Some(pid) = cursor {
            let row = self.flat_rows.iter().find(|r| r.id == pid)?;
            if !row.disabled {
                return Some(row.id);
            }
            cursor = row.parent_id;
        }
        None
    }

    fn handle_mouse(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        mouse_event: Option<MouseInput>,
    ) -> InputEffect {
        if matches!(
            mouse_event,
            Some(MouseInput::Scroll { .. } | MouseInput::ScrollRaw { .. })
        ) {
            return InputEffect::default();
        }

        match mouse_event {
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(count),
                button: MouseLogicalButton::Primary,
            }) => {
                let Some(pos) = event.mouse_position() else {
                    return InputEffect::default();
                };
                let Some(hit) = self.hit_row(bounds, pos) else {
                    self.last_body_click = None;
                    return InputEffect::default();
                };
                let row_idx = match hit {
                    TreeRowHit::Chevron(i) | TreeRowHit::Body(i) => i,
                };
                let Some(row) = self.flat_rows.get(row_idx) else {
                    return InputEffect::default();
                };
                if row.disabled {
                    self.last_body_click = None;
                    return InputEffect {
                        dirty: Dirty::empty(),
                        propagation: Propagation::Stop,
                        capture: PointerCapture::None,
                    };
                }

                let row_id = row.id;
                let is_branch = row.is_branch;
                let is_expanded = row.is_expanded;

                match hit {
                    TreeRowHit::Chevron(_) => {
                        self.last_body_click = None;
                        if is_branch && let Some(cb) = &self.on_toggle {
                            cb((row_id, !is_expanded));
                        }
                    }
                    TreeRowHit::Body(_) => {
                        let streak = match self.last_body_click {
                            Some((prev_id, prev_streak)) if count >= 2 && prev_id == row_id => {
                                prev_streak.saturating_add(1)
                            }
                            _ => 1,
                        };
                        self.last_body_click = Some((row_id, streak));
                        let is_double_click = streak >= 2 && streak.is_multiple_of(2);
                        if let Some(cb) = &self.on_select {
                            cb(row_id);
                        }
                        if is_branch
                            && is_double_click
                            && let Some(cb) = &self.on_toggle
                        {
                            cb((row_id, !is_expanded));
                        }
                    }
                }

                InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            None | Some(MouseInput::Moved { .. }) => {
                let next_hover = event
                    .mouse_position()
                    .and_then(|pos| self.hit_row(bounds, pos))
                    .map(|hit| match hit {
                        TreeRowHit::Chevron(i) | TreeRowHit::Body(i) => i,
                    })
                    .filter(|&i| self.flat_rows.get(i).is_some_and(|r| !r.disabled));
                let dirty = if self.hovered_row != next_hover {
                    self.hovered_row = next_hover;
                    Dirty::RENDER
                } else {
                    Dirty::empty()
                };
                InputEffect {
                    dirty,
                    propagation: Propagation::Continue,
                    capture: PointerCapture::None,
                }
            }
            _ => InputEffect::default(),
        }
    }

    fn handle_keyboard(&self, key: &KeyInput) -> InputEffect {
        if !self.focus_presence.is_direct() || !matches!(key.state(), ElementState::Pressed(_)) {
            return InputEffect::default();
        }
        if key.ctrl_held() || key.alt_held() || key.super_held() {
            return InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Continue,
                capture: PointerCapture::None,
            };
        }

        let current_idx = self
            .selected
            .and_then(|id| self.flat_rows.iter().position(|r| r.id == id));

        match key.logical_key() {
            Key::Named(NamedKey::ArrowDown) => {
                let target = match current_idx {
                    Some(idx) => self
                        .flat_rows
                        .iter()
                        .skip(idx + 1)
                        .find(|r| !r.disabled)
                        .map(|r| r.id),
                    None => self.flat_rows.iter().find(|r| !r.disabled).map(|r| r.id),
                };
                if let Some(id) = target
                    && self.selected != Some(id)
                    && let Some(cb) = &self.on_select
                {
                    cb(id);
                }
            }
            Key::Named(NamedKey::ArrowUp) => {
                let target = match current_idx {
                    Some(idx) => self
                        .flat_rows
                        .iter()
                        .take(idx)
                        .rev()
                        .find(|r| !r.disabled)
                        .map(|r| r.id),
                    None => self
                        .flat_rows
                        .iter()
                        .rev()
                        .find(|r| !r.disabled)
                        .map(|r| r.id),
                };
                if let Some(id) = target
                    && self.selected != Some(id)
                    && let Some(cb) = &self.on_select
                {
                    cb(id);
                }
            }
            Key::Named(NamedKey::Home) => {
                if let Some(id) = self.flat_rows.iter().find(|r| !r.disabled).map(|r| r.id)
                    && self.selected != Some(id)
                    && let Some(cb) = &self.on_select
                {
                    cb(id);
                }
            }
            Key::Named(NamedKey::End) => {
                if let Some(id) = self
                    .flat_rows
                    .iter()
                    .rev()
                    .find(|r| !r.disabled)
                    .map(|r| r.id)
                    && self.selected != Some(id)
                    && let Some(cb) = &self.on_select
                {
                    cb(id);
                }
            }
            Key::Named(NamedKey::ArrowRight) => {
                if let Some(row) = current_idx.and_then(|idx| self.flat_rows.get(idx))
                    && !row.disabled
                    && row.is_branch
                {
                    if !row.is_expanded {
                        if let Some(cb) = &self.on_toggle {
                            cb((row.id, true));
                        }
                    } else if let Some(child_id) = row.first_enabled_child
                        && let Some(cb) = &self.on_select
                    {
                        cb(child_id);
                    }
                }
            }
            Key::Named(NamedKey::ArrowLeft) => {
                if let Some(row) = current_idx.and_then(|idx| self.flat_rows.get(idx))
                    && !row.disabled
                {
                    if row.is_branch && row.is_expanded {
                        if let Some(cb) = &self.on_toggle {
                            cb((row.id, false));
                        }
                    } else if let Some(parent_id) = self.find_enabled_ancestor(row.parent_id)
                        && let Some(cb) = &self.on_select
                    {
                        cb(parent_id);
                    }
                }
            }
            Key::Named(NamedKey::Enter) => {
                if !key.is_repeat()
                    && let Some(row) = current_idx.and_then(|idx| self.flat_rows.get(idx))
                    && !row.disabled
                {
                    if row.is_branch {
                        if let Some(cb) = &self.on_toggle {
                            cb((row.id, !row.is_expanded));
                        }
                    } else if let Some(cb) = &self.on_select {
                        cb(row.id);
                    }
                }
            }
            Key::Character(text) if text == " " => {
                if !key.is_repeat()
                    && let Some(row) = current_idx.and_then(|idx| self.flat_rows.get(idx))
                    && !row.disabled
                {
                    if row.is_branch {
                        if let Some(cb) = &self.on_toggle {
                            cb((row.id, !row.is_expanded));
                        }
                    } else if let Some(cb) = &self.on_select {
                        cb(row.id);
                    }
                }
            }
            _ => {
                return InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Continue,
                    capture: PointerCapture::None,
                };
            }
        }

        InputEffect {
            dirty: Dirty::empty(),
            propagation: Propagation::Stop,
            capture: PointerCapture::None,
        }
    }
}

impl Widget for TreeViewWidget {
    type V = TreeView;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        self.on_toggle = view.on_toggle.clone();
        self.on_select = view.on_select.clone();

        let tree_changed = self.roots != view.roots || self.expanded != view.expanded;
        let prev_row_count = self.flat_rows.len();
        let prev_max_depth = self.flat_rows.iter().map(|r| r.depth).max().unwrap_or(0);

        if tree_changed {
            self.roots = view.roots.clone();
            self.expanded = view.expanded.clone();
            self.flat_rows = flatten_visible_nodes(&self.roots, &self.expanded);
        }

        let new_max_depth = self.flat_rows.iter().map(|r| r.depth).max().unwrap_or(0);
        let layout_changed = prev_row_count != self.flat_rows.len()
            || prev_max_depth != new_max_depth
            || style_row_height(self.style.as_ref()) != style_row_height(view.style.as_ref())
            || style_indent(self.style.as_ref()) != style_indent(view.style.as_ref())
            || style_chevron_size(self.style.as_ref()) != style_chevron_size(view.style.as_ref())
            || style_border_width(self.style.as_ref()) != style_border_width(view.style.as_ref())
            || style_padding(self.style.as_ref()) != style_padding(view.style.as_ref());

        let render_changed = tree_changed
            || layout_changed
            || self.selected != view.selected
            || self.show_guides != view.show_guides
            || self.style != view.style;

        self.selected = view.selected;
        self.show_guides = view.show_guides;
        self.style = view.style.clone();

        if let Some(hovered) = self.hovered_row
            && self.flat_rows.get(hovered).is_none_or(|r| r.disabled)
        {
            self.hovered_row = None;
        }

        let mut dirty = Dirty::empty();
        if layout_changed {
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
        FocusPolicy::TabStop
    }

    fn cursor(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> Option<CursorIcon> {
        let pos = ray.intersect_xy()?;
        let hit = self.hit_row(bounds, pos)?;
        let row_idx = match hit {
            TreeRowHit::Chevron(i) | TreeRowHit::Body(i) => i,
        };
        let row = self.flat_rows.get(row_idx)?;
        if row.disabled {
            None
        } else {
            Some(CursorIcon::Pointer)
        }
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> bool {
        has_positive_xy(bounds)
            && bounds.z >= 0.0
            && ray.intersect_xy().is_some_and(|[x, y]| {
                (0.0..=bounds.x).contains(&x) && (0.0..=bounds.y).contains(&y)
            })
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
        match event {
            WidgetEvent::HoverChanged(presence) => {
                if !presence.is_within() && self.hovered_row.take().is_some() {
                    return Dirty::RENDER;
                }
                Dirty::empty()
            }
            WidgetEvent::FocusChanged { presence, reason } => {
                let prev = self.focus_visible();
                self.focus_presence = presence;
                self.focus_reason = if presence.is_within() {
                    Some(reason)
                } else {
                    None
                };
                if self.focus_visible() != prev {
                    Dirty::RENDER
                } else {
                    Dirty::empty()
                }
            }
            WidgetEvent::CaptureLost | WidgetEvent::ActiveChanged(_) => Dirty::empty(),
        }
    }

    fn measure(
        &self,
        _constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        let border = self.border_width();
        let pad = self.padding();
        let max_depth = self.flat_rows.iter().map(|r| r.depth).max().unwrap_or(0) as f32;
        let max_indent = max_depth * self.indent();

        let min_w = border * 2.0 + pad.horizontal() + MIN_CONTENT_WIDTH;
        let pref_w = (border * 2.0
            + pad.horizontal()
            + max_indent
            + ROW_HORIZONTAL_PAD * 2.0
            + self.chevron_size()
            + CHEVRON_LABEL_GAP
            + DEFAULT_PREFERRED_CONTENT_WIDTH)
            .max(min_w);

        let natural_h = border * 2.0
            + pad.vertical()
            + (self.flat_rows.len() as f32) * self.row_height();

        sanitize_measured(
            Bounds::xy(min_w, natural_h),
            Bounds::xy(pref_w, natural_h),
            Bounds::xy(Constraints::UNBOUNDED, natural_h),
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
                inherited_style = TreeViewStyle::from_palette(&palette);
                &inherited_style
            }
        };

        let border = self.border_width();
        let pad = style.padding;
        let x0 = self.row_content_origin_x();
        let y0 = self.row_content_origin_y();
        let inner_w = (bounds.x - border * 2.0 - pad.horizontal()).max(0.0);
        let row_h = self.row_height();
        let indent = self.indent();
        let chevron_size = self.chevron_size();

        draw.mask = ShapeStyle::rounded_corners(style.radius).clip_mask(bounds, ctx);

        // 1. Container background.
        let bg_shape = ShapeStyle::rounded_corners(style.radius).fill(style.background);
        paint_visual_at(&bg_shape, bounds, [0.0, 0.0], ctx, &mut draw);

        // 2. Visible flattened rows: highlight, indent guides, disclosure chevron, and label.
        if row_h > 0.0 && inner_w > 0.0 {
            for (row_idx, row) in self.flat_rows.iter().enumerate() {
                let row_y = y0 + (row_idx as f32) * row_h;
                if row_y >= bounds.y - border {
                    break;
                }

                let is_selected = !row.disabled && self.selected == Some(row.id);
                let is_hovered = !row.disabled && self.hovered_row == Some(row_idx);

                let row_bg = if is_selected {
                    Some(style.row_selected_bg)
                } else if is_hovered {
                    Some(style.row_hover_bg)
                } else {
                    None
                };
                if let Some(bg) = row_bg
                    && !bg.is_transparent()
                {
                    let row_shape = ShapeStyle::rounded_corners(style.row_radius).fill(bg);
                    paint_visual_at(
                        &row_shape,
                        Bounds::xy(inner_w, row_h),
                        [x0, row_y],
                        ctx,
                        &mut draw,
                    );
                }

                // Vertical indent guide lines for each ancestor level.
                if self.show_guides
                    && row.depth > 0
                    && !style.guide_line_color.is_transparent()
                {
                    let guide_color = if is_selected {
                        style.selected_text_color.with_alpha(0.3)
                    } else {
                        style.guide_line_color
                    };
                    let guide = ShapeStyle::rect().fill(guide_color);
                    for level in 0..row.depth {
                        let gx = x0
                            + ROW_HORIZONTAL_PAD
                            + (level as f32) * indent
                            + chevron_size * 0.5
                            - GUIDE_LINE_WIDTH * 0.5;
                        if gx >= x0 && gx + GUIDE_LINE_WIDTH <= x0 + inner_w {
                            paint_visual_at(
                                &guide,
                                Bounds::xy(GUIDE_LINE_WIDTH, row_h),
                                [gx, row_y],
                                ctx,
                                &mut draw,
                            );
                        }
                    }
                }

                let chevron_x = x0 + ROW_HORIZONTAL_PAD + (row.depth as f32) * indent;
                let chevron_y = row_y + ((row_h - chevron_size) * 0.5).max(0.0);

                // Disclosure chevron for branch nodes.
                if row.is_branch && chevron_size > 0.0 {
                    let chevron_color = if row.disabled {
                        style.disabled_text_color
                    } else if is_selected {
                        style.selected_text_color
                    } else {
                        style.chevron_color
                    };
                    if let Some(paint) = build_chevron_paint(
                        chevron_size,
                        [chevron_x, chevron_y],
                        row.is_expanded,
                        chevron_color,
                        ctx,
                    ) {
                        draw.color.push(paint);
                    }
                }

                // Clipped single-line node label.
                let label_x = chevron_x + chevron_size + CHEVRON_LABEL_GAP;
                let label_w = (x0 + inner_w - ROW_HORIZONTAL_PAD - label_x).max(0.0);
                if label_w > 0.0 {
                    let mut text_style = style.text_style.clone();
                    if row.disabled {
                        text_style = text_style.color(style.disabled_text_color);
                    } else if is_selected {
                        text_style = text_style.color(style.selected_text_color);
                    }
                    paint_clipped_single_line_text(
                        &row.label,
                        &text_style,
                        TextAlign::Start,
                        [label_x, row_y, label_w, row_h],
                        ctx,
                        &mut draw,
                    );
                }
            }
        }

        // 3. Outer border or keyboard focus-visible ring.
        if self.focus_visible() {
            let focus_border = ShapeStyle::rounded_corners(style.radius)
                .stroke(FOCUS_RING_WIDTH, style.focus_ring_color);
            paint_visual_at(&focus_border, bounds, [0.0, 0.0], ctx, &mut draw);
        } else if border > 0.0 && !style.border_color.is_transparent() {
            let outer_border = ShapeStyle::rounded_corners(style.radius)
                .stroke(border, style.border_color);
            paint_visual_at(&outer_border, bounds, [0.0, 0.0], ctx, &mut draw);
        }

        draw
    }
}

/// Shapes, ellipsizes, vertically centers, and clips a single line of text to `rect` (`[x, y, w, h]`).
fn paint_clipped_single_line_text(
    text: &str,
    style: &TextStyle,
    align: TextAlign,
    rect: [f32; 4],
    ctx: &mut Context<'_>,
    out: &mut Draw,
) {
    let [x, y, w, h] = rect;
    if text.is_empty() || !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return;
    }

    let engine = ctx.get_or_init_resource(TextEngine::new);
    let content = TextContent::Plain(text.to_owned());
    let layout = if let Some(ellipsized) = engine.shape_ellipsized(
        &content,
        style,
        w,
        TextWrap::NoWrap,
        align,
        Some(1),
        Some(h),
    ) {
        ellipsized
    } else {
        let mut layout = engine.shape_content(&content, style, TextWrap::NoWrap);
        layout.break_lines(Some(w), align, Some(1));
        layout
    };

    let Some(mut paint) = build_text_paint(&layout, 1.0, ctx) else {
        return;
    };
    let text_h = layout.size()[1];
    let offset_y = y + ((h - text_h) * 0.5).max(0.0);
    let translation = Matrix4::new_translation(&Vector3::new(x, offset_y, 0.0));
    paint.transform = translation * paint.transform;
    paint.mask = Some(Mask {
        mesh: render_interface::unit_quad(),
        mask: solid_mask_source(),
        transform: Matrix4::new_translation(&Vector3::new(x, y, 0.0))
            * Matrix4::new_nonuniform_scaling(&Vector3::new(w, h, 1.0)),
    });
    out.color.push(paint);
}

/// Tessellates a crisp mitered 2-segment disclosure chevron (`>` when collapsed, `v` when expanded)
/// inside a `size x size` box at `origin`.
fn build_chevron_paint(
    size: f32,
    origin: [f32; 2],
    expanded: bool,
    color: Color,
    ctx: &mut Context<'_>,
) -> Option<Paint> {
    if !size.is_finite() || size <= 0.0 || color.is_transparent() {
        return None;
    }

    let (p0, p1, p2) = if expanded {
        (
            [origin[0] + size * 0.22, origin[1] + size * 0.35],
            [origin[0] + size * 0.50, origin[1] + size * 0.67],
            [origin[0] + size * 0.78, origin[1] + size * 0.35],
        )
    } else {
        (
            [origin[0] + size * 0.35, origin[1] + size * 0.22],
            [origin[0] + size * 0.67, origin[1] + size * 0.50],
            [origin[0] + size * 0.35, origin[1] + size * 0.78],
        )
    };
    let half_w = (size * 0.08).clamp(0.75, 2.0);

    let d1 = [p1[0] - p0[0], p1[1] - p0[1]];
    let len1 = d1[0].hypot(d1[1]);
    let d2 = [p2[0] - p1[0], p2[1] - p1[1]];
    let len2 = d2[0].hypot(d2[1]);
    if len1 <= 1e-4 || len2 <= 1e-4 {
        return None;
    }

    let t1 = [d1[0] / len1, d1[1] / len1];
    let t2 = [d2[0] / len2, d2[1] / len2];
    // Left-of-travel normals in Y-down screen space.
    let n1 = [t1[1], -t1[0]];
    let n2 = [t2[1], -t2[0]];

    let bis = [n1[0] + n2[0], n1[1] + n2[1]];
    let bis_len = bis[0].hypot(bis[1]);
    if bis_len <= 1e-4 {
        return None;
    }
    let bis_unit = [bis[0] / bis_len, bis[1] / bis_len];
    let cos_half = bis_unit[0] * n1[0] + bis_unit[1] * n1[1];
    if cos_half.abs() <= 1e-4 {
        return None;
    }
    let miter = half_w / cos_half;

    let pts = [
        [p0[0] + n1[0] * half_w, p0[1] + n1[1] * half_w],
        [p0[0] - n1[0] * half_w, p0[1] - n1[1] * half_w],
        [p1[0] + bis_unit[0] * miter, p1[1] + bis_unit[1] * miter],
        [p1[0] - bis_unit[0] * miter, p1[1] - bis_unit[1] * miter],
        [p2[0] + n2[0] * half_w, p2[1] + n2[1] * half_w],
        [p2[0] - n2[0] * half_w, p2[1] - n2[1] * half_w],
    ];

    let vertices: Vec<Vertex> = pts
        .into_iter()
        .map(|[x, y]| Vertex {
            position: [x, y, 0.0],
            uv: [0.5, 0.5],
        })
        .collect();
    // Strictly clockwise in Y-down, sharing the miter diagonal (2, 3) with zero overlap.
    let indices = vec![0, 2, 3, 0, 3, 1, 2, 4, 5, 2, 5, 3];
    let mesh = mesh_from_triangles(
        vertices,
        indices,
        Some([
            [origin[0], origin[1], 0.0],
            [origin[0] + size, origin[1] + size, 0.0],
        ]),
        true,
    )?;

    Some(Paint {
        mesh,
        texture: solid_texture(color, ctx),
        transform: Matrix4::identity(),
        opacity: 1.0,
        mask: None,
        reads_backdrop: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::metrics::Position;
    use matcha_better_tree::pass::{input, layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::tree::reconcile::DeclContext;
    use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
    use matcha_window::event::device_event::{
        Code, DeviceEventData, DeviceEventState, ElementState, Key, KeyInput, KeyboardState,
        Location, Modifiers, MouseInput, NamedKey,
    };

    use crate::function::KeyArea;

    fn sample_nodes() -> Vec<TreeNode> {
        vec![
            TreeNode::branch(
                1,
                "src",
                vec![
                    TreeNode::leaf(2, "lib.rs"),
                    TreeNode::branch(
                        3,
                        "control",
                        vec![
                            TreeNode::leaf(4, "disabled.rs").disabled(true),
                            TreeNode::leaf(5, "table.rs"),
                        ],
                    ),
                ],
            ),
            TreeNode::leaf(6, "Cargo.toml"),
        ]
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

    fn key_event(logical_key: Key, state: ElementState, modifiers: Modifiers) -> DeviceEvent {
        let mut snapshot = KeyboardState::new();
        snapshot.modifiers_changed(modifiers);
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
    fn flatten_visible_nodes_respects_expanded_set_and_tracks_parents() {
        let roots = sample_nodes();

        let collapsed = flatten_visible_nodes(&roots, &BTreeSet::new());
        let ids: Vec<u64> = collapsed.iter().map(|r| r.id).collect();
        assert_eq!(ids, vec![1, 6]);
        assert!(collapsed[0].is_branch);
        assert!(!collapsed[0].is_expanded);
        assert!(!collapsed[1].is_branch);

        let expanded_root = flatten_visible_nodes(&roots, &BTreeSet::from([1]));
        let ids: Vec<u64> = expanded_root.iter().map(|r| r.id).collect();
        assert_eq!(ids, vec![1, 2, 3, 6]);
        assert_eq!(expanded_root[1].parent_id, Some(1));
        assert_eq!(expanded_root[2].depth, 1);

        let expanded_all = flatten_visible_nodes(&roots, &BTreeSet::from([1, 3]));
        let ids: Vec<u64> = expanded_all.iter().map(|r| r.id).collect();
        assert_eq!(ids, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(expanded_all[2].first_enabled_child, Some(5));
        assert_eq!(expanded_all[4].parent_id, Some(3));
        assert_eq!(expanded_all[4].depth, 2);
    }

    #[test]
    fn chevron_click_row_body_click_and_branch_double_click_work() {
        let toggles = Arc::new(Mutex::new(Vec::new()));
        let selects = Arc::new(Mutex::new(Vec::new()));

        let make = |expanded: Vec<u64>, selected: Option<u64>| {
            let t_c = Arc::clone(&toggles);
            let s_c = Arc::clone(&selects);
            TreeView::new(sample_nodes())
                .expanded(expanded)
                .selected(selected)
                .key(99)
                .label("scene-tree")
                .on_toggle(move |id, exp| t_c.lock().expect("lock").push((id, exp)))
                .on_select(move |id| s_c.lock().expect("lock").push(id))
        };

        let initial = make(vec![], None);
        assert_eq!(View::key(&initial), Some(99));
        assert_eq!(View::label(&initial), Some("scene-tree"));

        let bounds = Bounds::xy(260.0, 220.0);
        let (mut tree, mut services, env) = setup_tree(&initial, bounds);
        let mut device = DeviceEventState::default();

        // Row 0 ("src"): border=1, pad.top=6 -> y in [7, 35).
        // Chevron starts at x = 1 + 6 + 6 = 13..27. Clicking x=18, y=20 toggles branch 1 -> true.
        click_at(&mut device, &mut tree, [18.0, 20.0], env, &mut services);
        assert_eq!(*toggles.lock().expect("lock"), vec![(1, true)]);
        assert!(selects.lock().expect("lock").is_empty());

        // Clicking row body (x=90, y=20) selects node 1.
        click_at(&mut device, &mut tree, [90.0, 20.0], env, &mut services);
        assert_eq!(*selects.lock().expect("lock"), vec![1]);
        assert_eq!(toggles.lock().expect("lock").len(), 1);

        // Immediate second click on same branch row body (double-click) also toggles expand!
        click_at(&mut device, &mut tree, [90.0, 20.0], env, &mut services);
        assert_eq!(*selects.lock().expect("lock"), vec![1, 1]);
        assert_eq!(*toggles.lock().expect("lock"), vec![(1, true), (1, true)]);

        // Render with expanded branches + selection + guides.
        tree.update(&make(vec![1, 3], Some(5)), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render tree view");
        assert!(!scene.phases[0].objects.is_empty());
    }

    #[test]
    fn keyboard_navigation_handles_arrows_left_right_enter_space_disabled_and_modifiers() {
        let toggles = Arc::new(Mutex::new(Vec::new()));
        let selects = Arc::new(Mutex::new(Vec::new()));
        let parent_keys = Arc::new(Mutex::new(Vec::new()));

        let make = |expanded: Vec<u64>, selected: Option<u64>| {
            let t_c = Arc::clone(&toggles);
            let s_c = Arc::clone(&selects);
            let pk_c = Arc::clone(&parent_keys);
            let tv = TreeView::new(sample_nodes())
                .expanded(expanded)
                .selected(selected)
                .palette(&ControlPalette::light())
                .on_toggle(move |id, exp| t_c.lock().expect("lock").push((id, exp)))
                .on_select(move |id| s_c.lock().expect("lock").push(id));
            KeyArea::new(tv)
                .focus_policy(FocusPolicy::None)
                .on_key_down(move |k| {
                    pk_c.lock().expect("lock").push(k.logical_key().clone());
                    Propagation::Continue
                })
        };

        let bounds = Bounds::xy(260.0, 220.0);
        let (mut tree, mut services, env) = setup_tree(&make(vec![], None), bounds);

        // Tab focuses TreeView.
        let tab = key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &tab, env, &mut services);
        parent_keys.lock().expect("lock").clear();

        // ArrowDown from None -> selects first enabled node (1).
        let down = key_event(Key::Named(NamedKey::ArrowDown), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &down, env, &mut services);
        assert_eq!(*selects.lock().expect("lock"), vec![1]);

        // ArrowRight on collapsed branch 1 -> emits on_toggle(1, true).
        tree.update(&make(vec![], Some(1)), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let right = key_event(Key::Named(NamedKey::ArrowRight), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &right, env, &mut services);
        assert_eq!(*toggles.lock().expect("lock"), vec![(1, true)]);

        // Now branch 1 is expanded; ArrowRight selects first enabled child (2).
        tree.update(&make(vec![1], Some(1)), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let _ = input::input(&mut tree, &right, env, &mut services);
        assert_eq!(*selects.lock().expect("lock"), vec![1, 2]);

        // Expand branch 3 (child 4 is disabled, child 5 is enabled).
        // Selecting 3 and pressing ArrowRight skips disabled child 4 and selects 5!
        tree.update(&make(vec![1, 3], Some(3)), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let _ = input::input(&mut tree, &right, env, &mut services);
        assert_eq!(*selects.lock().expect("lock"), vec![1, 2, 5]);

        // ArrowDown from 3 skips disabled 4 and selects 5; ArrowUp from 5 skips disabled 4 and selects 3.
        tree.update(&make(vec![1, 3], Some(5)), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let up = key_event(Key::Named(NamedKey::ArrowUp), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &up, env, &mut services);
        assert_eq!(*selects.lock().expect("lock"), vec![1, 2, 5, 3]);

        // ArrowLeft on leaf 5 -> jumps to parent branch 3.
        tree.update(&make(vec![1, 3], Some(5)), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let left = key_event(Key::Named(NamedKey::ArrowLeft), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &left, env, &mut services);
        assert_eq!(*selects.lock().expect("lock"), vec![1, 2, 5, 3, 3]);

        // ArrowLeft on expanded branch 3 -> collapses branch 3: on_toggle(3, false).
        tree.update(&make(vec![1, 3], Some(3)), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let _ = input::input(&mut tree, &left, env, &mut services);
        assert_eq!(*toggles.lock().expect("lock"), vec![(1, true), (3, false)]);

        // End -> node 6; Home -> node 1.
        let end = key_event(Key::Named(NamedKey::End), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &end, env, &mut services);
        tree.update(&make(vec![1], Some(6)), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let home = key_event(Key::Named(NamedKey::Home), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &home, env, &mut services);
        assert_eq!(*selects.lock().expect("lock"), vec![1, 2, 5, 3, 3, 6, 1]);

        // Enter / Space on expanded branch 1 -> toggles collapse (1, false).
        tree.update(&make(vec![1], Some(1)), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let enter = key_event(Key::Named(NamedKey::Enter), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &enter, env, &mut services);
        let space = key_event(Key::Character(" ".into()), ElementState::Pressed(1), Modifiers::empty());
        let _ = input::input(&mut tree, &space, env, &mut services);
        assert_eq!(
            *toggles.lock().expect("lock"),
            vec![(1, true), (3, false), (1, false), (1, false)]
        );

        // Modifier guard: Alt+Home and Ctrl+ArrowDown must pass through to parent KeyArea.
        assert!(parent_keys.lock().expect("lock").is_empty());
        let prev_selects = selects.lock().expect("lock").len();
        let alt_home = key_event(Key::Named(NamedKey::Home), ElementState::Pressed(1), Modifiers::ALT);
        let eff_alt = input::input(&mut tree, &alt_home, env, &mut services);
        assert_eq!(eff_alt.propagation, Propagation::Continue);
        let ctrl_down = key_event(
            Key::Named(NamedKey::ArrowDown),
            ElementState::Pressed(1),
            Modifiers::CONTROL,
        );
        let eff_ctrl = input::input(&mut tree, &ctrl_down, env, &mut services);
        assert_eq!(eff_ctrl.propagation, Propagation::Continue);
        assert_eq!(selects.lock().expect("lock").len(), prev_selects);
        assert_eq!(
            *parent_keys.lock().expect("lock"),
            vec![Key::Named(NamedKey::Home), Key::Named(NamedKey::ArrowDown)]
        );
    }

    #[test]
    fn tree_view_measures_natural_height_for_visible_rows() {
        struct MeasureProbe<V: View> {
            child: V,
            constraints: Constraints,
            out: Arc<Mutex<Option<Measured>>>,
        }
        struct MeasureProbeWidget<V: View> {
            constraints: Constraints,
            out: Arc<Mutex<Option<Measured>>>,
            _marker: std::marker::PhantomData<fn() -> V>,
        }
        impl<V: View> View for MeasureProbe<V> {
            type ChildData = ();
            fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
                MeasureProbeWidget {
                    constraints: self.constraints,
                    out: Arc::clone(&self.out),
                    _marker: std::marker::PhantomData,
                }
            }
            fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
                children.child(&self.child);
            }
        }
        impl<V: View> Widget for MeasureProbeWidget<V> {
            type V = MeasureProbe<V>;
            fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
                self.constraints = view.constraints;
                Dirty::LAYOUT
            }
            fn measure(
                &self,
                constraints: Constraints,
                mut children: MeasureChildren<'_, ()>,
                ctx: &mut Context<'_>,
            ) -> Measured {
                let mut res = Measured::default();
                children.for_each(|_, mut c| {
                    res = c.measure(constraints, ctx);
                });
                res
            }
            fn layout(
                &mut self,
                bounds: Bounds,
                mut children: Children<'_, ()>,
                ctx: &mut Context<'_>,
            ) -> LayoutEffect {
                children.for_each(|_, mut c| {
                    let m = c.measure(self.constraints, ctx);
                    *self.out.lock().expect("lock") = Some(m);
                    c.layout(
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

        let style = TreeViewStyle::default();
        let expected_h =
            style.border_width * 2.0 + style.padding.vertical() + 6.0 * style.row_height;

        let out = Arc::new(Mutex::new(None));
        let probe = MeasureProbe {
            child: TreeView::new(sample_nodes()).expanded([1, 3]).style(style),
            constraints: Constraints::new([0.0, 240.0], [0.0, 80.0], [0.0, 0.0]),
            out: Arc::clone(&out),
        };
        let (_tree, _services, _env) = setup_tree(&probe, Bounds::xy(240.0, 80.0));

        let measured = out.lock().expect("lock").expect("measured tree view");
        assert!((measured.min.y - expected_h).abs() < 1e-3);
        assert!((measured.preferred.y - expected_h).abs() < 1e-3);
        assert!((measured.max.y - expected_h).abs() < 1e-3);
    }

    #[test]
    fn tree_view_inherits_palette_switches_live_shadows_and_respects_overrides() {
        use matcha_better_tree::provide::Provide;

        let env = FrameEnv::default();
        let mut services = Services::new();
        let bounds = Bounds::xy(260.0, 200.0);

        let mut borderless = ControlPalette::light();
        borderless.border = Color::TRANSPARENT;

        let view = TreeView::new(sample_nodes()).expanded([1]).selected(Some(2));
        let mut tree = Tree::new();
        tree.update(&Provide::new(ControlPalette::dark(), view.clone()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let dark_scene = render::render(&mut tree, env, &mut services).expect("dark");
        let dark_count = dark_scene.phases[0].objects.len();

        tree.update(&Provide::new(ControlPalette::light(), view.clone()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let light_scene = render::render(&mut tree, env, &mut services).expect("light");
        assert_ne!(
            dark_scene.phases[0].objects[0].texture,
            light_scene.phases[0].objects[0].texture
        );

        tree.update(&Provide::new(borderless, view), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let borderless_scene = render::render(&mut tree, env, &mut services).expect("borderless");
        assert!(borderless_scene.phases[0].objects.len() < dark_count);

        // Subtree shadowing: inner Provide overrides outer Provide and prunes outer changes.
        let shadow_view = TreeView::new(sample_nodes()).expanded([1]).selected(Some(2));
        let mut shadow_tree = Tree::new();
        shadow_tree.update(
            &Provide::new(
                ControlPalette::dark(),
                Provide::new(borderless, shadow_view.clone()),
            ),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut shadow_tree, env, &mut services);
        layout::layout(&mut shadow_tree, bounds, env, &mut services);
        let shadow_1 = render::render(&mut shadow_tree, env, &mut services).expect("shadow 1");
        assert!(shadow_1.phases[0].objects.len() < dark_count);

        shadow_tree.update(
            &Provide::new(
                ControlPalette::light(),
                Provide::new(borderless, shadow_view),
            ),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut shadow_tree, env, &mut services);
        let shadow_2 = render::render(&mut shadow_tree, env, &mut services).expect("shadow 2");
        assert_eq!(
            shadow_1.phases[0].objects[0].texture,
            shadow_2.phases[0].objects[0].texture
        );

        // Explicit .palette(&dark) ignores ancestor Provide switches.
        let explicit = TreeView::new(sample_nodes())
            .expanded([1])
            .selected(Some(2))
            .palette(&ControlPalette::dark());
        let mut exp_tree = Tree::new();
        exp_tree.update(
            &Provide::new(ControlPalette::dark(), explicit.clone()),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut exp_tree, env, &mut services);
        layout::layout(&mut exp_tree, bounds, env, &mut services);
        let exp_dark = render::render(&mut exp_tree, env, &mut services).expect("exp dark");
        exp_tree.update(&Provide::new(borderless, explicit), env, &mut services);
        let _ = poll::poll(&mut exp_tree, env, &mut services);
        let exp_light = render::render(&mut exp_tree, env, &mut services).expect("exp light");
        assert_eq!(exp_light.phases[0].objects.len(), dark_count);
        assert_eq!(
            exp_dark.phases[0].objects[0].texture,
            exp_light.phases[0].objects[0].texture
        );
    }
}
