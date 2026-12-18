//! Single expandable disclosure section ([`Collapsible`] and [`CollapsibleStyle`]).
//!
//! `Collapsible` renders a rounded container with a clickable, keyboard-focusable header row
//! displaying a crisp geometric chevron (`▸` closed / `▾` open) and title text. When `open`
//! is `true`, its child content view is mounted underneath the header with configurable
//! padding; when `open` is `false`, the content view is unmounted cleanly. Its retained
//! `Widget` implementations stay private behind [`View::build`].

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, HitPolicy, InputEffect,
    LayoutEffect, MeasureChildren, MouseRay, Paint, View, Widget, WidgetEvent,
};
use nalgebra::{Matrix4, Vector3};
use render_interface::Vertex;

use crate::function::SharedCallback;
use crate::metrics::{
    EdgeInsets, sanitize_limit, sanitize_measured, sanitize_non_negative, sanitize_range,
};
use crate::model::resources::{has_positive_xy, mesh_from_triangles, solid_texture};
use crate::model::{
    Color, CornerRadius, FontWeight, PaintSink, ShapeStyle, Text, TextStyle, Visual,
};

use super::style::{
    ControlPalette, FOCUS_RING_WIDTH, PressableState, control_text_style, paint_visual_at,
    resolve_axis_fit,
};

const CHEVRON_BOX_SIZE: f32 = 12.0;
const CHEVRON_GAP: f32 = 8.0;

/// Complete visual and spacing descriptor for [`Collapsible`].
#[derive(Debug, Clone, PartialEq)]
pub struct CollapsibleStyle {
    /// Container surface fill color.
    pub background: Color,
    /// Header fill tint while hovered.
    pub header_hover_bg: Color,
    /// Header fill tint while pressed.
    pub header_pressed_bg: Color,
    /// Container border width in logical pixels (default `1.0`).
    pub border_width: f32,
    /// Container border color.
    pub border_color: Color,
    /// Container rounded corner radii (default `8.0` uniform).
    pub radius: CornerRadius,
    /// Inner padding around the clickable header row (default `12.0` horizontal, `10.0` vertical).
    pub header_padding: EdgeInsets,
    /// Inner padding surrounding the expanded content area (default `0.0` top, `12.0` right/bottom/left).
    pub content_padding: EdgeInsets,
    /// Fill color of the disclosure chevron glyph while enabled.
    pub chevron_color: Color,
    /// Typography used for the header title text while enabled.
    pub text_style: TextStyle,
    /// Foreground color used for the header title and chevron while disabled.
    pub disabled_text_color: Color,
    /// Keyboard focus-visible outline ring color drawn around the focused header.
    pub focus_ring_color: Color,
}

impl CollapsibleStyle {
    /// Derives a [`CollapsibleStyle`] from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            background: palette.surface_subtle,
            header_hover_bg: palette.surface_hover,
            header_pressed_bg: palette.surface_pressed,
            border_width: 1.0,
            border_color: palette.border,
            radius: CornerRadius::all(8.0),
            header_padding: EdgeInsets::symmetric(12.0, 10.0),
            content_padding: EdgeInsets::only(0.0, 12.0, 12.0, 12.0),
            chevron_color: palette.text_muted,
            text_style: control_text_style(palette.text).font_weight(FontWeight::SEMI_BOLD),
            disabled_text_color: palette.disabled_fg,
            focus_ring_color: palette.focus_ring,
        }
    }
}

impl Default for CollapsibleStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::dark())
    }
}

/// Controlled single disclosure section that toggles visibility of `content` via a clickable header.
///
/// The caller owns the authoritative `open` flag; clicking the header or activating it via
/// keyboard (`Enter` or `Space`) proposes `!open` through [`Collapsible::on_toggle`].
pub struct Collapsible<C: View> {
    header: CollapsibleHeader,
    content: C,
    key: Option<u64>,
    label: Option<String>,
}

impl<C: View> Collapsible<C> {
    /// Creates a controlled `Collapsible` section with `title`, `open` state, and `content`.
    #[must_use]
    pub fn new(title: impl Into<String>, open: bool, content: C) -> Self {
        let style = CollapsibleStyle::default();
        let text = Text::new(title).style(style.text_style.clone());
        Self {
            header: CollapsibleHeader {
                title: text,
                open,
                disabled: false,
                style,
                on_toggle: None,
            },
            content,
            key: None,
            label: None,
        }
    }

    /// Disables pointer and keyboard interaction on the disclosure header.
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        self.header.disabled = disabled;
        self.header.sync_title_style();
        self
    }

    /// Replaces the [`CollapsibleStyle`].
    #[must_use]
    pub fn style(mut self, style: CollapsibleStyle) -> Self {
        self.header.style = style;
        self.header.sync_title_style();
        self
    }

    /// Applies a [`CollapsibleStyle`] derived from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(CollapsibleStyle::from_palette(palette))
    }

    /// Registers a callback invoked with `!open` when the header is clicked or activated via keyboard.
    #[must_use]
    pub fn on_toggle(
        mut self,
        handler: impl Fn(bool) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.header.on_toggle = Some(Arc::new(handler));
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

impl<C: View> fmt::Debug for Collapsible<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Collapsible")
            .field("open", &self.header.open)
            .field("disabled", &self.header.disabled)
            .field("style", &self.header.style)
            .field("has_on_toggle", &self.header.on_toggle.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

const CHILD_HEADER: u8 = 0;
const CHILD_CONTENT: u8 = 1;

impl<C: View> View for Collapsible<C> {
    type ChildData = u8;

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        CollapsibleWidget::<C> {
            background: self.header.style.background,
            border_width: self.header.style.border_width,
            border_color: self.header.style.border_color,
            radius: self.header.style.radius,
            content_padding: self.header.style.content_padding,
            _marker: PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, Self::ChildData>) {
        children.child_with(&self.header, CHILD_HEADER);
        if self.header.open {
            children.child_with(&self.content, CHILD_CONTENT);
        }
    }
}

struct CollapsibleWidget<C: View> {
    background: Color,
    border_width: f32,
    border_color: Color,
    radius: CornerRadius,
    content_padding: EdgeInsets,
    _marker: PhantomData<fn() -> C>,
}

impl<C: View> CollapsibleWidget<C> {
    fn surface_shape(&self) -> ShapeStyle {
        let mut shape = ShapeStyle::rounded_corners(self.radius).fill(self.background);
        let bw = sanitize_non_negative(self.border_width);
        if bw > 0.0 && !self.border_color.is_transparent() {
            shape = shape.stroke(bw, self.border_color);
        }
        shape
    }
}

impl<C: View> Widget for CollapsibleWidget<C> {
    type V = Collapsible<C>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let style = &view.header.style;
        let layout_changed = self.content_padding != style.content_padding;
        let render_changed = self.background != style.background
            || sanitize_non_negative(self.border_width) != sanitize_non_negative(style.border_width)
            || self.border_color != style.border_color
            || self.radius != style.radius;

        self.background = style.background;
        self.border_width = style.border_width;
        self.border_color = style.border_color;
        self.radius = style.radius;
        self.content_padding = style.content_padding;

        let mut dirty = Dirty::empty();
        if layout_changed {
            dirty |= Dirty::LAYOUT;
        }
        if render_changed {
            dirty |= Dirty::RENDER;
        }
        dirty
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
        let header_constraints = Constraints::new([cx_min, cx_max], [0.0, cy_max], constraints.z);

        let mut header_m = Measured::default();
        let mut content_m = None;
        children.for_each(|&role, mut child| match role {
            CHILD_HEADER => {
                header_m = child.measure(header_constraints, ctx);
            }
            CHILD_CONTENT => {
                let rem_y_max = if cy_max.is_finite() {
                    (cy_max - header_m.preferred.y).max(0.0)
                } else {
                    Constraints::UNBOUNDED
                };
                let content_outer =
                    Constraints::new([cx_min, cx_max], [0.0, rem_y_max], constraints.z);
                let content_inner = self.content_padding.deflate_constraints(content_outer);
                content_m = Some(
                    self.content_padding
                        .inflate_measured(child.measure(content_inner, ctx)),
                );
            }
            _ => {}
        });

        let Some(cm) = content_m else {
            return header_m;
        };

        let max_x = if header_m.max.x.is_finite() && cm.max.x.is_finite() {
            header_m.max.x.max(cm.max.x)
        } else {
            Constraints::UNBOUNDED
        };
        let max_y = if header_m.max.y.is_finite() && cm.max.y.is_finite() {
            header_m.max.y + cm.max.y
        } else {
            Constraints::UNBOUNDED
        };

        sanitize_measured(
            Bounds::new(
                header_m.min.x.max(cm.min.x),
                header_m.min.y + cm.min.y,
                header_m.min.z.max(cm.min.z),
            ),
            Bounds::new(
                header_m.preferred.x.max(cm.preferred.x),
                header_m.preferred.y + cm.preferred.y,
                header_m.preferred.z.max(cm.preferred.z),
            ),
            Bounds::new(max_x, max_y, header_m.max.z.max(cm.max.z)),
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
        let header_constraints = Constraints::new([0.0, avail_w], [0.0, avail_h], z_range);

        let mut header_h = 0.0;
        children.for_each(|&role, mut child| match role {
            CHILD_HEADER => {
                let hm = child.measure(header_constraints, ctx);
                header_h = hm.preferred.y.min(avail_h).max(0.0);
                child.layout(
                    Position {
                        bounds: Bounds::new(avail_w, header_h, hm.preferred.z),
                        affine: Matrix4::identity(),
                    },
                    ctx,
                );
            }
            CHILD_CONTENT => {
                let rem_h = (avail_h - header_h).max(0.0);
                let inner = self
                    .content_padding
                    .deflate_bounds(Bounds::new(avail_w, rem_h, bounds.z));
                let affine = Matrix4::new_translation(&Vector3::new(
                    self.content_padding.left(),
                    header_h + self.content_padding.top(),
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

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        if !has_positive_xy(bounds) {
            return draw;
        }
        self.surface_shape()
            .paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        draw
    }
}

struct CollapsibleHeader {
    title: Text,
    open: bool,
    disabled: bool,
    style: CollapsibleStyle,
    on_toggle: Option<SharedCallback<bool>>,
}

impl CollapsibleHeader {
    fn sync_title_style(&mut self) {
        let resolved = if self.disabled {
            self.style
                .text_style
                .clone()
                .color(self.style.disabled_text_color)
        } else {
            self.style.text_style.clone()
        };
        let prev = std::mem::replace(&mut self.title, Text::new(""));
        self.title = prev.style(resolved);
    }
}

impl View for CollapsibleHeader {
    type ChildData = ();

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        CollapsibleHeaderWidget {
            open: self.open,
            style: self.style.clone(),
            pressable: PressableState::new(self.disabled),
            on_toggle: self.on_toggle.clone(),
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.title);
    }
}

struct CollapsibleHeaderWidget {
    open: bool,
    style: CollapsibleStyle,
    pressable: PressableState,
    on_toggle: Option<SharedCallback<bool>>,
}

impl CollapsibleHeaderWidget {
    fn header_corners(&self, inset: f32) -> CornerRadius {
        let tl = (self.style.radius.top_left() - inset).max(0.0);
        let tr = (self.style.radius.top_right() - inset).max(0.0);
        if self.open {
            CornerRadius::new(tl, tr, 0.0, 0.0)
        } else {
            let br = (self.style.radius.bottom_right() - inset).max(0.0);
            let bl = (self.style.radius.bottom_left() - inset).max(0.0);
            CornerRadius::new(tl, tr, br, bl)
        }
    }
}

impl Widget for CollapsibleHeaderWidget {
    type V = CollapsibleHeader;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let layout_changed = self.style.header_padding != view.style.header_padding;
        let render_changed = self.open != view.open || self.style != view.style;

        self.open = view.open;
        self.style = view.style.clone();
        self.on_toggle = view.on_toggle.clone();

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
        _ctx: &mut Context<'_>,
    ) -> InputEffect {
        let next_open = !self.open;
        let on_toggle = &self.on_toggle;
        self.pressable.handle_input(
            event,
            |ray| rect_hit_test(bounds, ray),
            || {
                if let Some(cb) = on_toggle {
                    cb(next_open);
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

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> bool {
        rect_hit_test(bounds, ray)
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let pad = self.style.header_padding;
        let prefix = pad.left() + CHEVRON_BOX_SIZE + CHEVRON_GAP;
        let horizontal_overhead = prefix + pad.right();
        let [cx_min, cx_max] = sanitize_range(constraints.x);
        let child_x_min = (cx_min - horizontal_overhead).max(0.0);
        let child_x_max = if cx_max.is_finite() {
            (cx_max - horizontal_overhead).max(0.0)
        } else {
            Constraints::UNBOUNDED
        };
        let cy_max = sanitize_limit(constraints.y[1]);
        let child_y_max = if cy_max.is_finite() {
            (cy_max - pad.vertical()).max(0.0)
        } else {
            Constraints::UNBOUNDED
        };
        let child_constraints = Constraints::new(
            [child_x_min.min(child_x_max), child_x_max],
            [0.0, child_y_max],
            constraints.z,
        );

        let mut tm = Measured::default();
        children.for_each(|_, mut child| {
            tm = child.measure(child_constraints, ctx);
        });

        let header_h = tm.preferred.y.max(CHEVRON_BOX_SIZE) + pad.vertical();
        let min_h = tm.min.y.max(CHEVRON_BOX_SIZE) + pad.vertical();
        sanitize_measured(
            Bounds::new(horizontal_overhead + tm.min.x, min_h, tm.min.z),
            Bounds::new(horizontal_overhead + tm.preferred.x, header_h, tm.preferred.z),
            Bounds::new(Constraints::UNBOUNDED, header_h, tm.max.z),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let pad = self.style.header_padding;
        let title_x = pad.left() + CHEVRON_BOX_SIZE + CHEVRON_GAP;
        let avail_w = (bounds.x - title_x - pad.right()).max(0.0);
        let avail_h = (bounds.y - pad.vertical()).max(0.0);
        let child_constraints =
            Constraints::new([0.0, avail_w], [0.0, avail_h], [0.0, bounds.z.max(0.0)]);

        children.for_each(|_, mut child| {
            let tm = child.measure(child_constraints, ctx);
            let tw = resolve_axis_fit(avail_w, tm.min.x, tm.max.x);
            let th = resolve_axis_fit(avail_h, tm.min.y, tm.max.y);
            let ty = ((bounds.y - th) * 0.5).max(0.0);
            child.layout(
                Position {
                    bounds: Bounds::new(tw, th, tm.preferred.z),
                    affine: Matrix4::new_translation(&Vector3::new(title_x, ty, 0.0)),
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        if !has_positive_xy(bounds) {
            return draw;
        }

        let click = self.pressable.click_state();
        let bw = if !self.style.border_color.is_transparent() {
            sanitize_non_negative(self.style.border_width)
        } else {
            0.0
        };

        let fill = if click.disabled {
            Color::TRANSPARENT
        } else if click.pressed {
            self.style.header_pressed_bg
        } else if click.hovered {
            self.style.header_hover_bg
        } else {
            Color::TRANSPARENT
        };

        if !fill.is_transparent() {
            let inset_bottom = if self.open { 0.0 } else { bw };
            let fw = (bounds.x - 2.0 * bw).max(0.0);
            let fh = (bounds.y - bw - inset_bottom).max(0.0);
            if fw > 0.0 && fh > 0.0 {
                let shape = ShapeStyle::rounded_corners(self.header_corners(bw)).fill(fill);
                paint_visual_at(&shape, Bounds::xy(fw, fh), [bw, bw], ctx, &mut draw);
            }
        }

        if click.focus_visible && !self.style.focus_ring_color.is_transparent() {
            let ring = ShapeStyle::rounded_corners(self.header_corners(0.0))
                .stroke(FOCUS_RING_WIDTH, self.style.focus_ring_color);
            paint_visual_at(&ring, bounds, [0.0, 0.0], ctx, &mut draw);
        }

        let chevron_color = if click.disabled {
            self.style.disabled_text_color
        } else {
            self.style.chevron_color
        };
        if !chevron_color.is_transparent() {
            let cx = self.style.header_padding.left();
            let cy = ((bounds.y - CHEVRON_BOX_SIZE) * 0.5).max(0.0);
            if let Some(paint) =
                build_chevron_paint(CHEVRON_BOX_SIZE, [cx, cy], self.open, chevron_color, ctx)
            {
                draw.color.push(paint);
            }
        }

        draw
    }
}

#[inline]
#[must_use]
fn rect_hit_test(bounds: Bounds, ray: MouseRay) -> bool {
    has_positive_xy(bounds)
        && bounds.z >= 0.0
        && ray
            .intersect_xy()
            .is_some_and(|[x, y]| (0.0..=bounds.x).contains(&x) && (0.0..=bounds.y).contains(&y))
}

/// Tessellates a crisp, non-overlapping geometric chevron triangle (`▸` closed / `▾` open)
/// inside a `box_size x box_size` square offset by `origin`.
pub(super) fn build_chevron_paint(
    box_size: f32,
    origin: [f32; 2],
    open: bool,
    color: Color,
    ctx: &mut Context<'_>,
) -> Option<Paint> {
    if !box_size.is_finite() || box_size <= 0.0 {
        return None;
    }
    let cx = origin[0] + box_size * 0.5;
    let cy = origin[1] + box_size * 0.5;
    let r = box_size * 0.44;

    // Clockwise winding in Y-down screen space; open is a +90 degree clockwise rotation of closed.
    let pts = if open {
        [
            [cx + r * 0.78, cy - r * 0.45],
            [cx, cy + r * 0.65],
            [cx - r * 0.78, cy - r * 0.45],
        ]
    } else {
        [
            [cx - r * 0.45, cy - r * 0.78],
            [cx + r * 0.65, cy],
            [cx - r * 0.45, cy + r * 0.78],
        ]
    };

    let vertices: Vec<Vertex> = pts
        .into_iter()
        .map(|[x, y]| Vertex {
            position: [x, y, 0.0],
            uv: [0.5, 0.5],
        })
        .collect();
    let mesh = mesh_from_triangles(
        vertices,
        vec![0, 1, 2],
        Some([
            [origin[0], origin[1], 0.0],
            [origin[0] + box_size, origin[1] + box_size, 0.0],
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
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::pass::{input, layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::widget::Propagation;
    use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
    use matcha_window::event::device_event::{
        Code, DeviceEventData, DeviceEventState, ElementState, Key, KeyInput, KeyboardState,
        Location, Modifiers, MouseInput, NamedKey,
    };

    #[derive(Clone)]
    struct CountingPanel {
        size: Bounds,
        builds: Arc<AtomicUsize>,
    }

    impl View for CountingPanel {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            self.builds.fetch_add(1, Ordering::SeqCst);
            self.clone()
        }
    }

    impl Widget for CountingPanel {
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
    fn collapsible_toggles_via_pointer_and_keyboard_and_mounts_content_only_when_open() {
        let emitted = Arc::new(Mutex::new(Vec::<bool>::new()));
        let builds = Arc::new(AtomicUsize::new(0));

        let make = |open: bool| {
            let emitted_c = Arc::clone(&emitted);
            Collapsible::new(
                "Advanced settings",
                open,
                CountingPanel {
                    size: Bounds::xy(200.0, 80.0),
                    builds: Arc::clone(&builds),
                },
            )
            .key(3)
            .label("adv-collapsible")
            .on_toggle(move |next| emitted_c.lock().expect("lock").push(next))
        };

        let closed = make(false);
        assert_eq!(View::key(&closed), Some(3));
        assert_eq!(View::label(&closed), Some("adv-collapsible"));
        assert!(format!("{closed:?}").contains("Collapsible"));

        let (mut tree, mut services, env) = setup_tree(&closed, Bounds::xy(280.0, 160.0));
        assert_eq!(builds.load(Ordering::SeqCst), 0);

        let mut device = DeviceEventState::default();

        // Clicking the header row emits `true` and reports Pointer cursor.
        click_at(&mut device, &mut tree, [60.0, 16.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Pointer);
        assert_eq!(*emitted.lock().expect("lock"), vec![true]);

        // Updating to open mounts content child.
        tree.update(&make(true), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(280.0, 160.0), env, &mut services);
        assert_eq!(builds.load(Ordering::SeqCst), 1);

        // Clicking inside content area below header does NOT emit toggle.
        click_at(&mut device, &mut tree, [60.0, 90.0], env, &mut services);
        assert_eq!(*emitted.lock().expect("lock"), vec![true]);

        // Tab focuses header and renders keyboard focus ring.
        let before_focus = render::render(&mut tree, env, &mut services).expect("render");
        let tab = key_event(
            &mut device,
            Code::Tab,
            Key::Named(NamedKey::Tab),
            ElementState::Pressed(0),
        );
        let _ = input::input(&mut tree, &tab, env, &mut services);
        let after_focus = render::render(&mut tree, env, &mut services).expect("render");
        assert!(after_focus.phases[0].objects.len() > before_focus.phases[0].objects.len());

        // Enter toggles open -> false.
        let enter = key_event(
            &mut device,
            Code::Enter,
            Key::Named(NamedKey::Enter),
            ElementState::Pressed(0),
        );
        let eff_enter = input::input(&mut tree, &enter, env, &mut services);
        assert_eq!(eff_enter.propagation, Propagation::Stop);
        assert_eq!(*emitted.lock().expect("lock"), vec![true, false]);

        // Sync closed then Space toggles false -> true.
        tree.update(&make(false), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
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
        assert_eq!(*emitted.lock().expect("lock"), vec![true, false, true]);
    }

    #[test]
    fn collapsible_respects_disabled_and_modifier_guard() {
        let emitted = Arc::new(Mutex::new(Vec::<bool>::new()));
        let emitted_c = Arc::clone(&emitted);

        let view = Collapsible::new("Shortcuts", false, Text::new("Body"))
            .on_toggle(move |v| emitted_c.lock().expect("lock").push(v));

        let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(260.0, 120.0));
        let mut device = DeviceEventState::default();

        let tab = key_event(
            &mut device,
            Code::Tab,
            Key::Named(NamedKey::Tab),
            ElementState::Pressed(0),
        );
        let _ = input::input(&mut tree, &tab, env, &mut services);

        // Alt+Enter must pass through.
        let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            Modifiers::ALT,
        )));
        let alt_enter = key_event(
            &mut device,
            Code::Enter,
            Key::Named(NamedKey::Enter),
            ElementState::Pressed(0),
        );
        let eff = input::input(&mut tree, &alt_enter, env, &mut services);
        assert_eq!(eff.propagation, Propagation::Continue);
        assert!(emitted.lock().expect("lock").is_empty());

        // Disabled collapsible ignores clicks and sets Default cursor.
        let emitted_d = Arc::clone(&emitted);
        let disabled = Collapsible::new("Locked", false, Text::new("Body"))
            .disabled(true)
            .on_toggle(move |v| emitted_d.lock().expect("lock").push(v));
        tree.update(&disabled, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        click_at(&mut device, &mut tree, [40.0, 16.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Default);
        assert!(emitted.lock().expect("lock").is_empty());
    }

    #[test]
    fn collapsible_measures_natural_height_without_inflating_and_supports_palettes() {
        use crate::layout::{Empty, LayoutExt, column};
        use crate::metrics::CrossAlign;

        let dark = CollapsibleStyle::from_palette(&ControlPalette::dark());
        let light = CollapsibleStyle::from_palette(&ControlPalette::light());
        assert_eq!(CollapsibleStyle::default(), dark);
        assert_ne!(dark.background, light.background);
        assert_eq!(dark.header_padding, EdgeInsets::symmetric(12.0, 10.0));
        assert_eq!(dark.content_padding, EdgeInsets::only(0.0, 12.0, 12.0, 12.0));

        let closed_obs = Arc::new(Mutex::new(None));
        let open_obs = Arc::new(Mutex::new(None));

        let page = column()
            .cross_align(CrossAlign::Stretch)
            .child(MeasureProbe {
                constraints: Constraints::from_max_bounds(Bounds::xy(320.0, 1000.0)),
                observed: Arc::clone(&closed_obs),
                child: Collapsible::new("Closed", false, Empty::new().sized_px(200.0, 100.0))
                    .palette(&ControlPalette::light()),
            })
            .child(MeasureProbe {
                constraints: Constraints::from_max_bounds(Bounds::xy(320.0, 1000.0)),
                observed: Arc::clone(&open_obs),
                child: Collapsible::new("Open", true, Empty::new().sized_px(200.0, 100.0)),
            });

        let (_tree, _services, _env) = setup_tree(&page, Bounds::xy(320.0, 1000.0));
        let cm = closed_obs.lock().expect("lock").expect("closed measured");
        let om = open_obs.lock().expect("lock").expect("open measured");

        assert!(cm.preferred.y > 20.0 && cm.preferred.y < 60.0);
        // Open height = header height + 100px content + 12px bottom padding.
        assert!((om.preferred.y - (cm.preferred.y + 112.0)).abs() < 1.0);
    }
}
