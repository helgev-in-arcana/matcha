//! Retained trigger button widget for [`Select`](super::Select).

use std::sync::Arc;

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, FocusReason, HitPolicy,
    InputEffect, InputPolicy, LayoutEffect, MeasureChildren, MouseRay, NextPoll, PointerCapture,
    PollEffect, Presence, Propagation, TreeContext, UiId, View, Widget, WidgetEvent, WidgetInput,
    WidgetRender, WidgetState,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{sanitize_measured, sanitize_non_negative, sanitize_range};
use crate::model::resources::has_positive_xy;
use crate::model::{Color, PaintSink, ShapeStyle, TextEngine, Visual};

use super::super::style::{ControlPalette, FOCUS_RING_WIDTH};
use super::paint::{
    build_trigger_chevron_paint, measure_single_line_text, paint_single_line_label,
    rounded_box_shape, select_text_style,
};
use super::state::{
    PopupState, has_command_modifier, initial_active_index, is_confirm_key,
    rect_hit_test,
};
use super::{Select, SelectOption, SelectStyle, apply_select_palette};

const CHEVRON_BOX_SIZE: f32 = 12.0;
const CHEVRON_GAP: f32 = 8.0;

impl View for Select {
    type W = SelectWidget;
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        mut ctx: TreeContext<'_>,
    ) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            let dirty = widget.update(self);
            (widget, dirty)
        } else {
            (
                Box::new(SelectWidget::from_view(self, ctx.context().node_id())),
                Dirty::empty(),
            )
        };
        let overlay = self.overlay(&widget.popup);
        ctx.children(|children| children.child(&overlay));
        (widget, dirty)
    }
}

pub struct SelectWidget {
    options: Arc<[SelectOption]>,
    selected: Option<usize>,
    placeholder: String,
    disabled: bool,
    invalid: bool,
    style: SelectStyle,
    explicit_palette: bool,
    popup: PopupState,
    last_open: bool,
    hover_presence: Presence,
    focus_presence: Presence,
    focus_reason: Option<FocusReason>,
    pressed: bool,
    font_version: Option<(u64, u64)>,
}

impl SelectWidget {
    #[must_use]
    fn from_view(view: &Select, trigger_id: Option<UiId>) -> Self {
        let popup = PopupState::new();
        popup.set_trigger_id(trigger_id);
        Self {
            options: Arc::clone(&view.options),
            selected: view.selected,
            placeholder: view.placeholder.clone(),
            disabled: view.disabled,
            invalid: view.invalid,
            style: view.style,
            explicit_palette: view.explicit_palette,
            popup,
            last_open: false,
            hover_presence: Presence::None,
            focus_presence: Presence::None,
            focus_reason: None,
            pressed: false,
            font_version: None,
        }
    }

    #[must_use]
    fn resolve_style(&self, ctx: &mut Context<'_>) -> SelectStyle {
        if self.explicit_palette {
            return self.style;
        }
        let palette = ctx
            .inherited::<ControlPalette>()
            .map_or_else(ControlPalette::default, |p| *p);
        apply_select_palette(self.style, &palette)
    }

    #[must_use]
    fn display_text(&self) -> (&str, bool) {
        if let Some(opt) = self.selected.and_then(|idx| self.options.get(idx)) {
            (&opt.label, false)
        } else {
            (&self.placeholder, true)
        }
    }

    #[inline]
    #[must_use]
    fn is_hovered(&self) -> bool {
        !self.disabled && self.hover_presence.is_within()
    }

    #[inline]
    #[must_use]
    fn is_focus_visible(&self) -> bool {
        !self.disabled
            && self.focus_presence.is_within()
            && matches!(self.focus_reason, Some(FocusReason::Keyboard))
    }

    fn resolve_background(&self, style: &SelectStyle) -> Color {
        if self.disabled {
            style.disabled_background
        } else if self.last_open {
            style.open_background
        } else if self.is_hovered() {
            style.hover_background
        } else {
            style.background
        }
    }

    fn resolve_border(&self, style: &SelectStyle, base_width: f32) -> (f32, Color) {
        if self.disabled {
            return (base_width, style.border_color);
        }
        let ring = self.is_focus_visible() || self.last_open;
        if self.invalid {
            let width = if ring {
                base_width.max(FOCUS_RING_WIDTH)
            } else {
                base_width
            };
            (width, style.invalid_border_color)
        } else if ring {
            (
                base_width.max(FOCUS_RING_WIDTH),
                style.focus_border_color,
            )
        } else {
            (base_width, style.border_color)
        }
    }

    fn handle_mouse(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        mouse_event: Option<MouseInput>,
    ) -> InputEffect {
        if self.disabled {
            return InputEffect::default();
        }
        match mouse_event {
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(_),
                button: MouseLogicalButton::Primary,
            }) => {
                if !event.mouse_ray().is_some_and(|ray| rect_hit_test(bounds, ray)) {
                    return InputEffect::default();
                }
                self.pressed = true;
                self.popup
                    .toggle(initial_active_index(&self.options, self.selected));
                InputEffect {
                    dirty: Dirty::RENDER,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::Shared,
                }
            }
            Some(MouseInput::Click {
                click_state: ElementState::LongPressed(_),
                button: MouseLogicalButton::Primary,
            }) if self.pressed => InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Stop,
                capture: PointerCapture::Shared,
            },
            Some(MouseInput::Click {
                click_state: ElementState::Released(_),
                button: MouseLogicalButton::Primary,
            }) if self.pressed => {
                self.pressed = false;
                InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            _ if self.pressed => InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Continue,
                capture: PointerCapture::Shared,
            },
            _ => InputEffect::default(),
        }
    }

    fn handle_keyboard(&mut self, key: &KeyInput) -> InputEffect {
        if self.disabled
            || !self.focus_presence.is_direct()
            || has_command_modifier(key)
            || !matches!(key.state(), ElementState::Pressed(_))
        {
            return InputEffect::default();
        }

        let logical = key.logical_key();
        let is_open_key = is_confirm_key(logical)
            || matches!(logical, Key::Named(NamedKey::ArrowDown | NamedKey::ArrowUp));

        if !is_open_key {
            return InputEffect::default();
        }

        if !key.is_repeat() {
            self.popup
                .open(initial_active_index(&self.options, self.selected));
        }
        InputEffect {
            dirty: Dirty::RENDER,
            propagation: Propagation::Stop,
            capture: PointerCapture::None,
        }
    }
}

impl SelectWidget {
    fn update(&mut self, view: &Select) -> Dirty {
        let prev_text = self.display_text().0;
        let next_text = view
            .selected
            .and_then(|idx| view.options.get(idx))
            .map_or(view.placeholder.as_str(), |opt| opt.label.as_str());

        let layout_changed = prev_text != next_text
            || sanitize_non_negative(self.style.height)
                != sanitize_non_negative(view.style.height)
            || sanitize_non_negative(self.style.min_width)
                != sanitize_non_negative(view.style.min_width)
            || sanitize_non_negative(self.style.padding_x)
                != sanitize_non_negative(view.style.padding_x)
            || sanitize_non_negative(self.style.font_size)
                != sanitize_non_negative(view.style.font_size);

        let render_changed = layout_changed
            || self.options != view.options
            || self.selected != view.selected
            || self.placeholder != view.placeholder
            || self.disabled != view.disabled
            || self.invalid != view.invalid
            || self.style != view.style
            || self.explicit_palette != view.explicit_palette;

        if !self.disabled && view.disabled {
            self.pressed = false;
            self.popup.close_silently();
        }

        self.options = Arc::clone(&view.options);
        self.selected = view.selected;
        self.placeholder.clone_from(&view.placeholder);
        self.disabled = view.disabled;
        self.invalid = view.invalid;
        self.style = view.style;
        self.explicit_palette = view.explicit_palette;

        let mut dirty = Dirty::empty();
        if layout_changed {
            dirty |= Dirty::LAYOUT;
        }
        if render_changed {
            dirty |= Dirty::RENDER;
        }
        dirty
    }
}

impl Widget for SelectWidget {
    type V = Select;

    fn poll(&mut self, state: WidgetState, mut pass: TreeContext<'_>) -> PollEffect {
        let open = self.popup.is_open();

        let mut extra_dirty = Dirty::empty();
        if open != self.last_open {
            self.last_open = open;
            extra_dirty |= Dirty::RENDER;
        }

        if let Some(engine) = pass.context().resource::<TextEngine>() {
            let version = engine.version();
            if self.font_version.is_some() && self.font_version != Some(version) {
                self.font_version = Some(version);
                extra_dirty |= Dirty::LAYOUT | Dirty::RENDER;
            }
        }

        state.effect(extra_dirty, NextPoll::Wait)
    }

    fn measure(
        &self,
        constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let [cx_min, cx_max] = sanitize_range(constraints.x);
        let min_w = sanitize_non_negative(self.style.min_width);
        let height = sanitize_non_negative(self.style.height);
        let pad_x = sanitize_non_negative(self.style.padding_x);

        let (label, _) = self.display_text();
        let text_w = if label.is_empty() {
            0.0
        } else {
            let engine = ctx.get_or_init_resource(TextEngine::new);
            let style = select_text_style(self.style.font_size, self.style.text_color);
            measure_single_line_text(&engine, label, &style)[0]
        };

        let natural_w = 2.0 * pad_x + text_w + CHEVRON_GAP + CHEVRON_BOX_SIZE;
        let pref_w = min_w.max(natural_w);
        let min_x = if cx_max.is_finite() {
            min_w.min(cx_max)
        } else {
            min_w
        };
        let pref_x = if cx_max.is_finite() {
            pref_w.clamp(cx_min.min(cx_max), cx_max)
        } else {
            pref_w.max(cx_min)
        };

        sanitize_measured(
            Bounds::xy(min_x, height),
            Bounds::xy(pref_x, height),
            Bounds::xy(Constraints::UNBOUNDED, height),
        )
    }

    fn layout(
        &mut self,
        _bounds: Bounds,
        _children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let engine = ctx.get_or_init_resource(TextEngine::new);
        self.font_version = Some(engine.version());
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for SelectWidget {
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
        let prev_hovered = self.is_hovered();
        let prev_focus = self.is_focus_visible();
        match event {
            WidgetEvent::AppLifecycle(_) => return Dirty::empty(),
            WidgetEvent::HoverChanged(presence) => {
                self.hover_presence = presence;
            }
            WidgetEvent::FocusChanged { presence, reason } => {
                self.focus_presence = presence;
                self.focus_reason = presence.is_within().then_some(reason);
            }
            WidgetEvent::CaptureLost => {
                self.pressed = false;
            }
            WidgetEvent::PressedChanged(_) => {}
        }
        if self.is_hovered() != prev_hovered || self.is_focus_visible() != prev_focus {
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }

    fn input_policy(&self) -> InputPolicy {
        InputPolicy {
            hit: HitPolicy::OPAQUE,
            focus: if self.disabled {
                FocusPolicy::None
            } else {
                FocusPolicy::TabStop
            },
            ..Default::default()
        }
    }

    fn cursor(
        &self,
        _bounds: Bounds,
        _ray: MouseRay,
        _ctx: &mut Context<'_>,
    ) -> Option<CursorIcon> {
        (!self.disabled).then_some(CursorIcon::Pointer)
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> bool {
        rect_hit_test(bounds, ray)
    }
}

impl WidgetRender for SelectWidget {
    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        if !has_positive_xy(bounds) {
            return draw;
        }

        let style = self.resolve_style(ctx);
        let radius = sanitize_non_negative(style.radius);
        let base_bw = sanitize_non_negative(style.border_width);
        let pad_x = sanitize_non_negative(style.padding_x);
        let bg = self.resolve_background(&style);
        let (border_w, border_color) = self.resolve_border(&style, base_bw);

        rounded_box_shape(radius, bg, border_w, border_color).paint(
            bounds,
            ctx,
            &mut PaintSink::new(&mut draw),
        );

        let chevron_color = if self.disabled {
            style.disabled_text_color
        } else {
            style.chevron_color
        };
        let chevron_x = (bounds.x - pad_x - CHEVRON_BOX_SIZE).max(pad_x);
        let chevron_y = ((bounds.y - CHEVRON_BOX_SIZE) * 0.5).max(0.0);
        if !chevron_color.is_transparent()
            && chevron_x + CHEVRON_BOX_SIZE <= bounds.x + 0.5
            && let Some(paint) = build_trigger_chevron_paint(
                CHEVRON_BOX_SIZE,
                [chevron_x, chevron_y],
                self.last_open,
                chevron_color,
                ctx,
            )
        {
            draw.color.push(paint);
        }

        let (label, is_placeholder) = self.display_text();
        let text_avail_w = (bounds.x - 2.0 * pad_x - CHEVRON_GAP - CHEVRON_BOX_SIZE).max(0.0);
        let text_color = if self.disabled {
            style.disabled_text_color
        } else if is_placeholder {
            style.placeholder_color
        } else {
            style.text_color
        };

        let text_clip = ShapeStyle::rect()
            .clip_mask(Bounds::xy(text_avail_w, bounds.y), ctx)
            .map(|mut m| {
                m.transform =
                    Matrix4::new_translation(&Vector3::new(pad_x, 0.0, 0.0)) * m.transform;
                m
            });
        paint_single_line_label(
            label,
            style.font_size,
            text_color,
            [pad_x, 0.0],
            text_avail_w,
            bounds.y,
            text_clip.as_ref(),
            ctx,
            &mut draw,
        );

        draw
    }
}
