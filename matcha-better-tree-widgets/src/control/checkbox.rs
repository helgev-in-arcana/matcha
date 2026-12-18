//! Tri-state checkbox toggle control ([`Checkbox`], [`CheckState`], and [`CheckboxStyle`]).
//!
//! `Checkbox` renders a rounded check indicator (empty, crisp checkmark mesh, or
//! indeterminate horizontal bar) alongside an optional text label. The entire row is
//! clickable and keyboard-focusable (`TabStop`), emitting the next boolean state on
//! activation. Its retained `Widget` stays private behind [`View::build`].

use std::fmt;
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
    sanitize_limit, sanitize_measured, sanitize_non_negative, sanitize_range,
};
use crate::model::resources::{has_positive_xy, mesh_from_triangles, solid_texture};
use crate::model::{Color, CornerRadius, ShapeStyle, Text, TextStyle};

use super::style::{
    ControlPalette, FOCUS_RING_WIDTH, PressableState, control_text_style, paint_visual_at,
    resolve_axis_fit,
};

/// Explicit tri-state value for [`Checkbox`], preventing invalid multi-boolean combinations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum CheckState {
    /// Deselected state (empty box).
    #[default]
    Unchecked,
    /// Selected state (filled accent box with checkmark).
    Checked,
    /// Partially selected state (filled accent box with horizontal dash).
    Indeterminate,
}

impl CheckState {
    /// Returns `true` only for [`Self::Checked`].
    #[must_use]
    pub const fn is_checked(self) -> bool {
        matches!(self, Self::Checked)
    }

    /// Returns the next boolean emitted when this checkbox is activated:
    /// `Unchecked` and `Indeterminate` transition to `true`; `Checked` transitions to `false`.
    #[must_use]
    pub const fn next_bool(self) -> bool {
        !matches!(self, Self::Checked)
    }
}

impl From<bool> for CheckState {
    fn from(checked: bool) -> Self {
        if checked {
            Self::Checked
        } else {
            Self::Unchecked
        }
    }
}

/// Complete visual styling descriptor for [`Checkbox`].
#[derive(Debug, Clone, PartialEq)]
pub struct CheckboxStyle {
    /// Width and height of the square indicator box in logical pixels (default `18.0`).
    pub box_size: f32,
    /// Corner radii of the indicator box (default `4.0` uniform).
    pub radius: CornerRadius,
    /// Horizontal spacing between the box and optional label text (default `8.0`).
    pub gap: f32,
    /// Fill color when unchecked at rest.
    pub unchecked_bg: Color,
    /// Fill color when checked or indeterminate.
    pub checked_bg: Color,
    /// Fill color when unchecked and hovered/pressed.
    pub hover_bg: Color,
    /// Border color when unchecked at rest.
    pub border_color: Color,
    /// Border color when unchecked and hovered/pressed.
    pub hover_border_color: Color,
    /// Checkmark and indeterminate bar foreground color.
    pub check_color: Color,
    /// Keyboard focus-visible ring color.
    pub focus_ring_color: Color,
    /// Box fill color when disabled.
    pub disabled_bg: Color,
    /// Box border color when disabled.
    pub disabled_border_color: Color,
    /// Checkmark / bar foreground color when disabled.
    pub disabled_check_color: Color,
    /// Typography used for the optional label text while enabled.
    pub text_style: TextStyle,
    /// Foreground color used for the optional label text while disabled.
    pub disabled_text_color: Color,
}

impl CheckboxStyle {
    /// Derives a [`CheckboxStyle`] from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            box_size: 18.0,
            radius: CornerRadius::all(4.0),
            gap: 8.0,
            unchecked_bg: palette.well,
            checked_bg: palette.accent,
            hover_bg: palette.surface_hover,
            border_color: palette.border_strong,
            hover_border_color: palette.accent,
            check_color: palette.text_on_accent,
            focus_ring_color: palette.focus_ring,
            disabled_bg: palette.disabled_bg,
            disabled_border_color: palette.border,
            disabled_check_color: palette.disabled_fg,
            text_style: control_text_style(palette.text),
            disabled_text_color: palette.disabled_fg,
        }
    }
}

impl Default for CheckboxStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::dark())
    }
}

/// Interactive checkbox supporting boolean ([`Checkbox::new`]) and tri-state
/// ([`Checkbox::tristate`]) values with an optional adjacent label.
#[derive(Clone)]
pub struct Checkbox {
    state: CheckState,
    text: Option<Text>,
    disabled: bool,
    style: CheckboxStyle,
    on_change: Option<SharedCallback<bool>>,
    key: Option<u64>,
    label: Option<String>,
}

impl Checkbox {
    /// Creates a two-state `Checkbox` from a boolean `checked` value.
    #[must_use]
    pub fn new(checked: bool) -> Self {
        Self::tristate(CheckState::from(checked))
    }

    /// Creates a `Checkbox` in an explicit [`CheckState`].
    #[must_use]
    pub fn tristate(state: CheckState) -> Self {
        Self {
            state,
            text: None,
            disabled: false,
            style: CheckboxStyle::default(),
            on_change: None,
            key: None,
            label: None,
        }
    }

    /// Attaches an optional text label rendered beside the checkbox indicator.
    #[must_use]
    pub fn text(mut self, text: impl Into<String>) -> Self {
        let style = self.resolved_text_style();
        self.text = Some(Text::new(text).style(style));
        self
    }

    /// Disables pointer and keyboard interaction.
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self.sync_text_style();
        self
    }

    /// Replaces the [`CheckboxStyle`].
    #[must_use]
    pub fn style(mut self, style: CheckboxStyle) -> Self {
        self.style = style;
        self.sync_text_style();
        self
    }

    /// Applies a [`CheckboxStyle`] derived from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(CheckboxStyle::from_palette(palette))
    }

    /// Registers a callback invoked with the next boolean value on click or keyboard activation.
    ///
    /// Activating `Unchecked` or `Indeterminate` emits `true`; activating `Checked` emits `false`.
    #[must_use]
    pub fn on_change(mut self, handler: impl Fn(bool) + utils::MaybeSendSync + 'static) -> Self {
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

    fn resolved_text_style(&self) -> TextStyle {
        if self.disabled {
            self.style.text_style.clone().color(self.style.disabled_text_color)
        } else {
            self.style.text_style.clone()
        }
    }

    fn sync_text_style(&mut self) {
        let resolved = self.resolved_text_style();
        if let Some(text) = self.text.as_mut() {
            let prev = std::mem::replace(text, Text::new(""));
            *text = prev.style(resolved);
        }
    }
}

impl fmt::Debug for Checkbox {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Checkbox")
            .field("state", &self.state)
            .field("text", &self.text)
            .field("disabled", &self.disabled)
            .field("style", &self.style)
            .field("has_on_change", &self.on_change.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl View for Checkbox {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        CheckboxWidget {
            state: self.state,
            style: self.style.clone(),
            pressable: PressableState::new(self.disabled),
            on_change: self.on_change.clone(),
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        if let Some(text) = &self.text {
            children.child(text);
        }
    }
}

struct CheckboxWidget {
    state: CheckState,
    style: CheckboxStyle,
    pressable: PressableState,
    on_change: Option<SharedCallback<bool>>,
}

impl CheckboxWidget {
    fn box_size(&self) -> f32 {
        sanitize_non_negative(self.style.box_size)
    }

    fn gap(&self) -> f32 {
        sanitize_non_negative(self.style.gap)
    }

    fn box_shape(&self) -> ShapeStyle {
        let click = self.pressable.click_state();
        let active = matches!(self.state, CheckState::Checked | CheckState::Indeterminate);

        let fill = if click.disabled {
            self.style.disabled_bg
        } else if active {
            if click.pressed {
                self.style.checked_bg.lerp(Color::BLACK, 0.14)
            } else if click.hovered {
                self.style.checked_bg.lerp(Color::WHITE, 0.10)
            } else {
                self.style.checked_bg
            }
        } else if click.hovered || click.pressed {
            self.style.hover_bg
        } else {
            self.style.unchecked_bg
        };

        let mut shape = ShapeStyle::rounded_corners(self.style.radius).fill(fill);
        if click.focus_visible {
            shape = shape.stroke(FOCUS_RING_WIDTH, self.style.focus_ring_color);
        } else if click.disabled {
            shape = shape.stroke(1.5, self.style.disabled_border_color);
        } else if !active {
            let border_color = if click.hovered || click.pressed {
                self.style.hover_border_color
            } else {
                self.style.border_color
            };
            shape = shape.stroke(1.5, border_color);
        }
        shape
    }
}

impl Widget for CheckboxWidget {
    type V = Checkbox;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let layout_changed = sanitize_non_negative(self.style.box_size)
            != sanitize_non_negative(view.style.box_size)
            || sanitize_non_negative(self.style.gap) != sanitize_non_negative(view.style.gap);
        let render_changed = self.state != view.state || self.style != view.style;

        self.state = view.state;
        self.style = view.style.clone();
        self.on_change = view.on_change.clone();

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
        let next_value = self.state.next_bool();
        let on_change = &self.on_change;
        self.pressable.handle_input(
            event,
            |ray| rect_hit_test(bounds, ray),
            || {
                if let Some(cb) = on_change {
                    cb(next_value);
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
        let box_size = self.box_size();
        let prefix = box_size + self.gap();
        let [cx_min, cx_max] = sanitize_range(constraints.x);
        let child_x_min = (cx_min - prefix).max(0.0);
        let child_x_max = if cx_max.is_finite() {
            (cx_max - prefix).max(0.0)
        } else {
            Constraints::UNBOUNDED
        };
        let child_constraints = Constraints::new(
            [child_x_min.min(child_x_max), child_x_max],
            [0.0, sanitize_limit(constraints.y[1])],
            constraints.z,
        );

        let mut text_m = None;
        children.for_each(|_, mut child| {
            let m = child.measure(child_constraints, ctx);
            if text_m.is_none() {
                text_m = Some(m);
            }
        });

        let Some(tm) = text_m else {
            return Measured::exact(Bounds::xy(box_size, box_size));
        };

        let max_x = if tm.max.x.is_finite() {
            prefix + tm.max.x
        } else {
            Constraints::UNBOUNDED
        };
        let max_y = if tm.max.y.is_finite() {
            box_size.max(tm.max.y)
        } else {
            Constraints::UNBOUNDED
        };
        sanitize_measured(
            Bounds::new(prefix + tm.min.x, box_size.max(tm.min.y), tm.min.z),
            Bounds::new(
                prefix + tm.preferred.x,
                box_size.max(tm.preferred.y),
                tm.preferred.z,
            ),
            Bounds::new(max_x, max_y, tm.max.z),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let prefix = self.box_size() + self.gap();
        let avail_w = (bounds.x - prefix).max(0.0);
        let avail_h = bounds.y.max(0.0);
        let child_constraints = Constraints::new([0.0, avail_w], [0.0, avail_h], [0.0, bounds.z.max(0.0)]);
        children.for_each(|_, mut child| {
            let tm = child.measure(child_constraints, ctx);
            let tw = resolve_axis_fit(avail_w, tm.min.x, tm.max.x);
            let th = resolve_axis_fit(avail_h, tm.min.y, tm.max.y);
            let ty = ((avail_h - th) * 0.5).max(0.0);
            child.layout(
                Position {
                    bounds: Bounds::new(tw, th, tm.preferred.z),
                    affine: Matrix4::new_translation(&Vector3::new(prefix, ty, 0.0)),
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        let box_size = self.box_size();
        if !has_positive_xy(bounds) || box_size <= 0.0 {
            return draw;
        }

        let box_y = ((bounds.y - box_size) * 0.5).max(0.0);
        let box_bounds = Bounds::xy(box_size, box_size);
        paint_visual_at(&self.box_shape(), box_bounds, [0.0, box_y], ctx, &mut draw);

        let glyph_color = if self.pressable.click_state().disabled {
            self.style.disabled_check_color
        } else {
            self.style.check_color
        };

        if glyph_color.is_transparent() {
            return draw;
        }

        match self.state {
            CheckState::Unchecked => {}
            CheckState::Checked => {
                if let Some(paint) = build_checkmark_paint(box_size, [0.0, box_y], glyph_color, ctx)
                {
                    draw.color.push(paint);
                }
            }
            CheckState::Indeterminate => {
                let bar_w = box_size * 0.56;
                let bar_h = (box_size * 0.13).clamp(1.5, 3.0).min(box_size);
                let bar_x = (box_size - bar_w) * 0.5;
                let bar_y = box_y + (box_size - bar_h) * 0.5;
                let bar = ShapeStyle::rounded(bar_h * 0.5).fill(glyph_color);
                paint_visual_at(&bar, Bounds::xy(bar_w, bar_h), [bar_x, bar_y], ctx, &mut draw);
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

/// Tessellates a crisp, non-overlapping 2-segment mitered checkmark polyline inside a
/// `box_size x box_size` square offset by `origin`.
fn build_checkmark_paint(
    box_size: f32,
    origin: [f32; 2],
    color: Color,
    ctx: &mut Context<'_>,
) -> Option<Paint> {
    if !box_size.is_finite() || box_size <= 0.0 {
        return None;
    }

    let p0 = [origin[0] + box_size * 0.22, origin[1] + box_size * 0.52];
    let p1 = [origin[0] + box_size * 0.42, origin[1] + box_size * 0.72];
    let p2 = [origin[0] + box_size * 0.78, origin[1] + box_size * 0.30];
    let half_w = (box_size * 0.075).clamp(0.85, 2.5);

    let d1 = [p1[0] - p0[0], p1[1] - p0[1]];
    let len1 = d1[0].hypot(d1[1]);
    let d2 = [p2[0] - p1[0], p2[1] - p1[1]];
    let len2 = d2[0].hypot(d2[1]);
    if len1 <= 1e-4 || len2 <= 1e-4 {
        return None;
    }

    let t1 = [d1[0] / len1, d1[1] / len1];
    let t2 = [d2[0] / len2, d2[1] / len2];
    // Left-of-travel normals in Y-down screen space point into the interior of the V.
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

    fn key_event(logical_key: Key, state: ElementState) -> DeviceEvent {
        let mut snapshot = KeyboardState::new();
        snapshot.modifiers_changed(Modifiers::empty());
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
    fn checkbox_emits_expected_next_bool_across_all_three_states_and_keyboard() {
        assert!(CheckState::Unchecked.next_bool());
        assert!(CheckState::Indeterminate.next_bool());
        assert!(!CheckState::Checked.next_bool());
        assert!(CheckState::Checked.is_checked());
        assert!(!CheckState::Indeterminate.is_checked());

        let emitted = Arc::new(Mutex::new(Vec::new()));
        let make = |state: CheckState| {
            let emitted_c = Arc::clone(&emitted);
            Checkbox::tristate(state)
                .text("Enable notifications")
                .key(42)
                .label("notif-cb")
                .on_change(move |v| emitted_c.lock().expect("lock").push(v))
        };

        let initial = make(CheckState::Unchecked);
        assert_eq!(View::key(&initial), Some(42));
        assert_eq!(View::label(&initial), Some("notif-cb"));

        let (mut tree, mut services, env) = setup_tree(&initial, Bounds::xy(180.0, 24.0));
        let mut device = DeviceEventState::default();

        // Clicking on the label portion (well past the 18px box) activates the row.
        click_at(&mut device, &mut tree, [120.0, 12.0], env, &mut services);
        assert_eq!(*emitted.lock().expect("lock"), vec![true]);

        // Checked -> emits false via Space key after Tab focus.
        tree.update(&make(CheckState::Checked), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(180.0, 24.0), env, &mut services);
        let tab = key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(1));
        let _ = input::input(&mut tree, &tab, env, &mut services);
        let space_down = key_event(Key::Character(" ".into()), ElementState::Pressed(1));
        let _ = input::input(&mut tree, &space_down, env, &mut services);
        let space_up = key_event(Key::Character(" ".into()), ElementState::Released(1));
        let _ = input::input(&mut tree, &space_up, env, &mut services);
        assert_eq!(*emitted.lock().expect("lock"), vec![true, false]);

        // Indeterminate -> emits true on Enter.
        tree.update(&make(CheckState::Indeterminate), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let enter = key_event(Key::Named(NamedKey::Enter), ElementState::Pressed(1));
        let _ = input::input(&mut tree, &enter, env, &mut services);
        assert_eq!(*emitted.lock().expect("lock"), vec![true, false, true]);
    }

    #[test]
    fn checkbox_renders_distinct_paint_layers_and_respects_disabled() {
        let emitted = Arc::new(Mutex::new(Vec::new()));
        let emitted_c = Arc::clone(&emitted);

        // Standalone (no label) Checked checkbox renders box fill + checkmark mesh = 2 objects.
        let checked = Checkbox::new(true);
        let (mut tree, mut services, env) = setup_tree(&checked, Bounds::xy(18.0, 18.0));
        let checked_scene = render::render(&mut tree, env, &mut services).expect("render checked");
        assert_eq!(checked_scene.phases[0].objects.len(), 2);

        // Indeterminate renders box fill + horizontal bar = 2 objects.
        tree.update(&Checkbox::tristate(CheckState::Indeterminate), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let ind_scene = render::render(&mut tree, env, &mut services).expect("render ind");
        assert_eq!(ind_scene.phases[0].objects.len(), 2);

        // Disabled checkbox ignores pointer clicks.
        let disabled = Checkbox::new(false)
            .disabled(true)
            .on_change(move |v| emitted_c.lock().expect("lock").push(v));
        tree.update(&disabled, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let mut device = DeviceEventState::default();
        click_at(&mut device, &mut tree, [9.0, 9.0], env, &mut services);
        assert!(emitted.lock().expect("lock").is_empty());
    }
}
