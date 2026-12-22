//! Pill toggle switch control ([`Switch`] and [`SwitchStyle`]).
//!
//! `Switch` renders a rounded pill track with a sliding circular thumb and an optional
//! adjacent text label. The entire row is clickable and keyboard-focusable (`TabStop`),
//! emitting `!checked` on activation. Its retained `Widget` stays private behind [`View::build`].

use std::borrow::Cow;
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, HitPolicy, InputEffect,
    LayoutEffect, MeasureChildren, MouseRay, PollEffect, PollInfo, View, Widget, WidgetEvent,
};
use nalgebra::{Matrix4, Vector3};

use crate::function::SharedCallback;
use crate::metrics::{
    sanitize_limit, sanitize_measured, sanitize_non_negative, sanitize_range,
};
use crate::model::resources::has_positive_xy;
use crate::model::text::TextContent;
use crate::model::{
    Color, PaintSink, ShapeStyle, TextAlign, TextEngine, TextStyle, TextVisual, TextWrap, Visual,
};

use super::style::{
    ControlPalette, FOCUS_RING_WIDTH, PressableState, control_text_style, paint_visual_at,
    resolve_axis_fit,
};

/// Complete visual styling descriptor for [`Switch`].
#[derive(Debug, Clone, PartialEq)]
pub struct SwitchStyle {
    /// Pill track width in logical pixels (default `38.0`).
    pub track_width: f32,
    /// Pill track height in logical pixels (default `22.0`).
    pub track_height: f32,
    /// Circular thumb diameter in logical pixels (default `16.0`).
    pub thumb_size: f32,
    /// Horizontal spacing between the track and optional label text (default `8.0`).
    pub gap: f32,
    /// Track fill color when off at rest.
    pub off_track: Color,
    /// Track fill color when off and hovered/pressed.
    pub off_track_hover: Color,
    /// Track fill color when on at rest.
    pub on_track: Color,
    /// Track fill color when on and hovered.
    pub on_track_hover: Color,
    /// Thumb fill color while enabled.
    pub thumb: Color,
    /// Track fill color while disabled.
    pub disabled_track: Color,
    /// Thumb fill color while disabled.
    pub disabled_thumb: Color,
    /// Track border color when off or disabled.
    pub border_color: Color,
    /// Keyboard focus-visible outline color.
    pub focus_ring_color: Color,
    /// Typography used for the optional label text while enabled.
    pub text_style: TextStyle,
    /// Foreground color used for the optional label text while disabled.
    pub disabled_text_color: Color,
}

impl SwitchStyle {
    /// Derives a [`SwitchStyle`] from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            track_width: 38.0,
            track_height: 22.0,
            thumb_size: 16.0,
            gap: 8.0,
            off_track: palette.well,
            off_track_hover: palette.surface_hover,
            on_track: palette.accent,
            on_track_hover: palette.accent_hover,
            thumb: palette.text_on_accent,
            disabled_track: palette.disabled_bg,
            disabled_thumb: palette.disabled_fg,
            border_color: palette.border_strong,
            focus_ring_color: palette.focus_ring,
            text_style: control_text_style(palette.text),
            disabled_text_color: palette.disabled_fg,
        }
    }
}

impl Default for SwitchStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::dark())
    }
}

#[derive(Debug, Clone, PartialEq)]
enum SwitchAppearance {
    Inherited,
    Explicit(Box<SwitchStyle>),
}

impl SwitchAppearance {
    #[must_use]
    fn layout_style(&self) -> Cow<'_, SwitchStyle> {
        match self {
            Self::Inherited => Cow::Owned(SwitchStyle::default()),
            Self::Explicit(style) => Cow::Borrowed(style.as_ref()),
        }
    }

    #[must_use]
    fn resolve(&self, ctx: &mut Context<'_>) -> Cow<'_, SwitchStyle> {
        match self {
            Self::Inherited => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                Cow::Owned(SwitchStyle::from_palette(&palette))
            }
            Self::Explicit(style) => Cow::Borrowed(style.as_ref()),
        }
    }
}

/// Interactive on/off pill toggle switch with an optional adjacent text label.
pub struct Switch {
    checked: bool,
    text: Option<String>,
    disabled: bool,
    appearance: SwitchAppearance,
    on_change: Option<SharedCallback<bool>>,
    key: Option<u64>,
    label: Option<String>,
    text_slot: OnceLock<SwitchLabel>,
}

impl Clone for Switch {
    fn clone(&self) -> Self {
        Self {
            checked: self.checked,
            text: self.text.clone(),
            disabled: self.disabled,
            appearance: self.appearance.clone(),
            on_change: self.on_change.clone(),
            key: self.key,
            label: self.label.clone(),
            text_slot: OnceLock::new(),
        }
    }
}

impl Switch {
    /// Creates a `Switch` with the given `checked` state.
    #[must_use]
    pub fn new(checked: bool) -> Self {
        Self {
            checked,
            text: None,
            disabled: false,
            appearance: SwitchAppearance::Inherited,
            on_change: None,
            key: None,
            label: None,
            text_slot: OnceLock::new(),
        }
    }

    /// Attaches an optional text label rendered beside the switch track.
    #[must_use]
    pub fn text(mut self, text: impl Into<String>) -> Self {
        let _ = self.text_slot.take();
        self.text = Some(text.into());
        self
    }

    /// Disables pointer and keyboard interaction.
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        let _ = self.text_slot.take();
        self.disabled = disabled;
        self
    }

    /// Replaces the [`SwitchStyle`].
    #[must_use]
    pub fn style(mut self, style: SwitchStyle) -> Self {
        let _ = self.text_slot.take();
        self.appearance = SwitchAppearance::Explicit(Box::new(style));
        self
    }

    /// Applies a [`SwitchStyle`] derived from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(SwitchStyle::from_palette(palette))
    }

    /// Registers a callback invoked with `!checked` on click or keyboard activation.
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
}

impl fmt::Debug for Switch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Switch")
            .field("checked", &self.checked)
            .field("text", &self.text)
            .field("disabled", &self.disabled)
            .field("appearance", &self.appearance)
            .field("has_on_change", &self.on_change.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl View for Switch {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        SwitchWidget {
            checked: self.checked,
            appearance: self.appearance.clone(),
            pressable: PressableState::new(self.disabled),
            on_change: self.on_change.clone(),
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        if let Some(text) = &self.text {
            let slot = self.text_slot.get_or_init(|| SwitchLabel {
                text: text.clone(),
                disabled: self.disabled,
                appearance: self.appearance.clone(),
            });
            children.child(slot);
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct SwitchLabel {
    text: String,
    disabled: bool,
    appearance: SwitchAppearance,
}

impl View for SwitchLabel {
    type ChildData = ();

    fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        let initial_version = ctx
            .context()
            .resource::<TextEngine>()
            .map(|engine| engine.version());
        SwitchLabelWidget {
            text: self.text.clone(),
            disabled: self.disabled,
            appearance: self.appearance.clone(),
            font_version: Mutex::new(initial_version),
        }
    }
}

struct SwitchLabelWidget {
    text: String,
    disabled: bool,
    appearance: SwitchAppearance,
    font_version: Mutex<Option<(u64, u64)>>,
}

impl SwitchLabelWidget {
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

impl Widget for SwitchLabelWidget {
    type V = SwitchLabel;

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
        let text_style = if self.disabled {
            style.text_style.clone().color(style.disabled_text_color)
        } else {
            style.text_style.clone()
        };
        let visual = TextVisual::new(self.text.clone()).style(text_style);
        let mut draw = Draw::default();
        visual.paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        draw
    }
}

struct SwitchWidget {
    checked: bool,
    appearance: SwitchAppearance,
    pressable: PressableState,
    on_change: Option<SharedCallback<bool>>,
}

impl SwitchWidget {
    fn track_width(&self) -> f32 {
        sanitize_non_negative(self.appearance.layout_style().track_width)
    }

    fn track_height(&self) -> f32 {
        sanitize_non_negative(self.appearance.layout_style().track_height)
    }

    fn gap(&self) -> f32 {
        sanitize_non_negative(self.appearance.layout_style().gap)
    }

    fn track_shape(&self, style: &SwitchStyle, track_h: f32) -> ShapeStyle {
        let click = self.pressable.click_state();
        let fill = if click.disabled {
            style.disabled_track
        } else if self.checked {
            if click.pressed {
                style.on_track.lerp(Color::BLACK, 0.12)
            } else if click.hovered {
                style.on_track_hover
            } else {
                style.on_track
            }
        } else if click.hovered || click.pressed {
            style.off_track_hover
        } else {
            style.off_track
        };

        let mut shape = ShapeStyle::rounded(track_h * 0.5).fill(fill);
        if click.focus_visible {
            shape = shape.stroke(FOCUS_RING_WIDTH, style.focus_ring_color);
        } else if !self.checked || click.disabled {
            shape = shape.stroke(1.0, style.border_color);
        }
        shape
    }
}

impl Widget for SwitchWidget {
    type V = Switch;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let prev_layout = self.appearance.layout_style();
        let next_layout = view.appearance.layout_style();
        let layout_changed = sanitize_non_negative(prev_layout.track_width)
            != sanitize_non_negative(next_layout.track_width)
            || sanitize_non_negative(prev_layout.track_height)
                != sanitize_non_negative(next_layout.track_height)
            || sanitize_non_negative(prev_layout.gap) != sanitize_non_negative(next_layout.gap);
        let render_changed = self.checked != view.checked || self.appearance != view.appearance;

        self.checked = view.checked;
        self.appearance = view.appearance.clone();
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
        let next_value = !self.checked;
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
        let track_w = self.track_width();
        let track_h = self.track_height();
        let prefix = track_w + self.gap();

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
            return Measured::exact(Bounds::xy(track_w, track_h));
        };

        let max_x = if tm.max.x.is_finite() {
            prefix + tm.max.x
        } else {
            Constraints::UNBOUNDED
        };
        let max_y = if tm.max.y.is_finite() {
            track_h.max(tm.max.y)
        } else {
            Constraints::UNBOUNDED
        };
        sanitize_measured(
            Bounds::new(prefix + tm.min.x, track_h.max(tm.min.y), tm.min.z),
            Bounds::new(
                prefix + tm.preferred.x,
                track_h.max(tm.preferred.y),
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
        let prefix = self.track_width() + self.gap();
        let avail_w = (bounds.x - prefix).max(0.0);
        let avail_h = bounds.y.max(0.0);
        let child_constraints =
            Constraints::new([0.0, avail_w], [0.0, avail_h], [0.0, bounds.z.max(0.0)]);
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
        let style = self.appearance.resolve(ctx);
        let track_w = sanitize_non_negative(style.track_width);
        let track_h = sanitize_non_negative(style.track_height);
        if !has_positive_xy(bounds) || track_w <= 0.0 || track_h <= 0.0 {
            return draw;
        }

        let track_y = ((bounds.y - track_h) * 0.5).max(0.0);
        paint_visual_at(
            &self.track_shape(&style, track_h),
            Bounds::xy(track_w, track_h),
            [0.0, track_y],
            ctx,
            &mut draw,
        );

        let thumb_d = sanitize_non_negative(style.thumb_size)
            .min(track_h)
            .min(track_w);
        if thumb_d > 0.0 {
            let inset = ((track_h - thumb_d) * 0.5).max(0.0);
            let thumb_x = if self.checked {
                (track_w - inset - thumb_d).max(inset)
            } else {
                inset
            };
            let thumb_y = track_y + inset;
            let thumb_color = if self.pressable.click_state().disabled {
                style.disabled_thumb
            } else {
                style.thumb
            };
            let thumb = ShapeStyle::circle().fill(thumb_color);
            paint_visual_at(
                &thumb,
                Bounds::xy(thumb_d, thumb_d),
                [thumb_x, thumb_y],
                ctx,
                &mut draw,
            );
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
    fn switch_toggles_via_pointer_and_keyboard_and_moves_thumb_position() {
        let emitted = Arc::new(Mutex::new(Vec::new()));
        let make = |checked: bool| {
            let emitted_c = Arc::clone(&emitted);
            Switch::new(checked)
                .text("Dark mode")
                .key(9)
                .label("theme-switch")
                .on_change(move |v| emitted_c.lock().expect("lock").push(v))
        };

        let off_view = make(false);
        assert_eq!(View::key(&off_view), Some(9));
        assert_eq!(View::label(&off_view), Some("theme-switch"));

        let (mut tree, mut services, env) = setup_tree(&off_view, Bounds::xy(140.0, 24.0));
        let mut device = DeviceEventState::default();

        click_at(&mut device, &mut tree, [100.0, 12.0], env, &mut services);
        assert_eq!(*emitted.lock().expect("lock"), vec![true]);

        // Update to checked=true and toggle off with Space after Tab focus.
        tree.update(&make(true), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let tab = key_event(Key::Named(NamedKey::Tab), ElementState::Pressed(1));
        let _ = input::input(&mut tree, &tab, env, &mut services);
        let space_down = key_event(Key::Character(" ".into()), ElementState::Pressed(1));
        let _ = input::input(&mut tree, &space_down, env, &mut services);
        let space_up = key_event(Key::Character(" ".into()), ElementState::Released(1));
        let _ = input::input(&mut tree, &space_up, env, &mut services);
        assert_eq!(*emitted.lock().expect("lock"), vec![true, false]);

        // Standalone off vs on switch thumb translation moves from left inset (3px) to right (19px).
        let (mut s_tree, mut s_services, s_env) =
            setup_tree(&Switch::new(false), Bounds::xy(38.0, 22.0));
        let off_scene = render::render(&mut s_tree, s_env, &mut s_services).expect("render off");
        // Off track has fill + border + thumb = 3 objects; thumb is last.
        assert_eq!(off_scene.phases[0].objects.len(), 3);
        let off_thumb_x = off_scene.phases[0].objects[2].transform[(0, 3)];
        assert!((off_thumb_x - 3.0).abs() < 1e-4);

        s_tree.update(&Switch::new(true), s_env, &mut s_services);
        let _ = poll::poll(&mut s_tree, s_env, &mut s_services);
        let on_scene = render::render(&mut s_tree, s_env, &mut s_services).expect("render on");
        // On track has fill + thumb = 2 objects; thumb is last.
        assert_eq!(on_scene.phases[0].objects.len(), 2);
        let on_thumb_x = on_scene.phases[0].objects[1].transform[(0, 3)];
        assert!((on_thumb_x - 19.0).abs() < 1e-4);
    }

    #[test]
    fn disabled_switch_ignores_input() {
        let emitted = Arc::new(Mutex::new(Vec::new()));
        let emitted_c = Arc::clone(&emitted);
        let view = Switch::new(false)
            .palette(&ControlPalette::light())
            .disabled(true)
            .on_change(move |v| emitted_c.lock().expect("lock").push(v));

        let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(38.0, 22.0));
        let mut device = DeviceEventState::default();
        click_at(&mut device, &mut tree, [19.0, 11.0], env, &mut services);
        assert!(emitted.lock().expect("lock").is_empty());
    }

    #[test]
    fn switch_inherits_provided_control_palette_and_respects_explicit_override() {
        use std::path::Path;

        use matcha_better_tree::provide::Provide;

        use crate::model::{GenericFamily, TextEngine};

        let setup_with_font = |view: &Provide<ControlPalette, Switch>| {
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
            layout::layout(&mut tree, Bounds::xy(140.0, 24.0), env, &mut services);
            (tree, services, env)
        };

        let dark = ControlPalette::dark();
        let light = ControlPalette::light();

        let make_inherited = || Switch::new(false).text("Dark mode");
        let (mut tree, mut services, env) = setup_with_font(&Provide::new(dark, make_inherited()));
        let dark_textures: Vec<_> = render::render(&mut tree, env, &mut services)
            .expect("dark")
            .phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        // Track fill + track border + thumb + label text = 4 objects.
        assert_eq!(dark_textures.len(), 4);

        tree.update(&Provide::new(light, make_inherited()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let light_textures: Vec<_> = render::render(&mut tree, env, &mut services)
            .expect("light")
            .phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        assert_eq!(light_textures.len(), 4);
        assert_ne!(light_textures[0], dark_textures[0], "track fill must update");
        assert_ne!(light_textures[1], dark_textures[1], "track border must update");
        assert_ne!(light_textures[3], dark_textures[3], "label text must update");

        let make_explicit = || Switch::new(false).text("Dark mode").palette(&dark);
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
