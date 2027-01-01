//! Anchored dropdown option list view & widget for [`Select`](super::Select).

use std::sync::Arc;

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Extent, Measured};
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, HitPolicy, InputEffect,
    InputPolicy, LayoutEffect, Mask, MeasureChildren, MouseRay, NextPoll, PointerCapture,
    PollEffect, TreeContext, View, Widget, WidgetEvent, WidgetInput, WidgetRender, WidgetState,
    apply_widget,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};
use nalgebra::{Matrix4, Vector3};

use crate::function::{
    ScrollAxis, ScrollOffset, SharedCallback, SmoothScroll, SmoothScroller, WheelOutcome,
};
use crate::metrics::{
    has_positive_xy, rect_hit_test, sanitize_bounds, sanitize_measured, sanitize_non_negative,
    sanitize_range,
};
use crate::model::{Color, PaintSink, ShapeStyle, TextEngine, Visual};

use super::super::has_command_modifier;
use super::super::label::layout_font_changes;
use super::super::style::{ControlPalette, FOCUS_RING_WIDTH, paint_visual_at_masked};
use super::paint::{
    build_checkmark_paint, measure_single_line_text, paint_single_line_label, rounded_box_shape,
    select_text_style,
};
use super::state::{
    PopupState, first_enabled_option, is_confirm_key, is_option_enabled, last_enabled_option,
    next_enabled_option, prev_enabled_option, sanitize_active_index,
};
use super::{ChoiceOption, SelectStyle, apply_select_palette};

const CHECK_BOX_SIZE: f32 = 14.0;
const CHECK_GAP: f32 = 8.0;
const SCROLL_EPSILON: f32 = 1e-4;

pub struct SelectMenu {
    popup: PopupState,
    options: Arc<[ChoiceOption]>,
    selected: Option<usize>,
    style: SelectStyle,
    explicit_palette: bool,
    smooth_scroll: Option<SmoothScroll>,
    on_change: Option<SharedCallback<usize>>,
}

impl SelectMenu {
    #[must_use]
    pub fn new(
        popup: PopupState,
        options: Arc<[ChoiceOption]>,
        selected: Option<usize>,
        style: SelectStyle,
        explicit_palette: bool,
        smooth_scroll: Option<SmoothScroll>,
        on_change: Option<SharedCallback<usize>>,
    ) -> Self {
        Self {
            popup,
            options,
            selected,
            style,
            explicit_palette,
            smooth_scroll,
            on_change,
        }
    }
}

impl View for SelectMenu {
    type W = SelectMenuWidget;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        apply_widget(
            widget,
            || SelectMenuWidget {
                popup: self.popup.clone(),
                options: Arc::clone(&self.options),
                selected: self.selected,
                style: self.style,
                explicit_palette: self.explicit_palette,
                on_change: self.on_change.clone(),
                last_open: false,
                active_index: None,
                hovered_index: None,
                pressed_index: None,
                last_mouse_pos: None,
                scroll_offset: 0.0,
                max_scroll: 0.0,
                scroller: SmoothScroller::with_override(self.smooth_scroll),
                menu_bounds: Bounds::default(),
                pending_scroll_to_active: false,
                font_version: None,
            },
            |widget| widget.update(self),
        )
    }
}

pub struct SelectMenuWidget {
    popup: PopupState,
    options: Arc<[ChoiceOption]>,
    selected: Option<usize>,
    style: SelectStyle,
    explicit_palette: bool,
    on_change: Option<SharedCallback<usize>>,
    last_open: bool,
    active_index: Option<usize>,
    hovered_index: Option<usize>,
    pressed_index: Option<usize>,
    last_mouse_pos: Option<[f32; 2]>,
    scroll_offset: f32,
    max_scroll: f32,
    scroller: SmoothScroller,
    menu_bounds: Bounds,
    pending_scroll_to_active: bool,
    font_version: Option<(u64, u64)>,
}

impl SelectMenuWidget {
    #[must_use]
    fn resolve_style(&self, ctx: &mut Context<'_>) -> SelectStyle {
        if self.explicit_palette {
            return self.style;
        }
        let palette = ControlPalette::inherited(ctx);
        apply_select_palette(self.style, &palette)
    }
    #[inline]
    #[must_use]
    fn is_enabled(&self, idx: usize) -> bool {
        is_option_enabled(&self.options, idx)
    }

    #[inline]
    #[must_use]
    fn menu_padding(&self) -> f32 {
        sanitize_non_negative(self.style.menu_padding)
    }

    #[inline]
    #[must_use]
    fn item_height(&self) -> f32 {
        sanitize_non_negative(self.style.item_height)
    }

    #[inline]
    #[must_use]
    fn inner_viewport_height(&self) -> f32 {
        (self.menu_bounds.y - 2.0 * self.menu_padding()).max(0.0)
    }

    #[inline]
    fn active_capture(&self) -> PointerCapture {
        if self.pressed_index.is_some() {
            PointerCapture::Shared
        } else {
            PointerCapture::None
        }
    }

    #[must_use]
    fn option_at_point(&self, pos: [f32; 2]) -> Option<usize> {
        if !self.last_open || !pos[0].is_finite() || !pos[1].is_finite() {
            return None;
        }
        let pad = self.menu_padding();
        let item_h = self.item_height();
        if item_h <= 0.0 {
            return None;
        }
        let inner_w = (self.menu_bounds.x - 2.0 * pad).max(0.0);
        let inner_h = (self.menu_bounds.y - 2.0 * pad).max(0.0);
        if inner_w <= 0.0 || inner_h <= 0.0 {
            return None;
        }
        if pos[0] < pad || pos[0] > pad + inner_w || pos[1] < pad || pos[1] > pad + inner_h {
            return None;
        }
        let content_y = pos[1] - pad + self.scroll_offset;
        if content_y < 0.0 {
            return None;
        }
        let idx = (content_y / item_h).floor() as usize;
        (idx < self.options.len()).then_some(idx)
    }

    #[must_use]
    fn enabled_option_at_point(&self, pos: [f32; 2]) -> Option<usize> {
        self.option_at_point(pos).filter(|&i| self.is_enabled(i))
    }

    #[must_use]
    fn effective_active_index(&self) -> Option<usize> {
        sanitize_active_index(&self.options, self.active_index, self.selected)
    }

    fn set_active(&mut self, next: Option<usize>) {
        self.active_index = next;
        self.popup.set_active(next);
    }

    fn scroll_active_into_view(&mut self, viewport_h: f32) {
        let Some(idx) = self.active_index else {
            return;
        };
        let item_h = self.item_height();
        if item_h <= 0.0 || viewport_h <= 0.0 {
            return;
        }
        self.scroller.cancel();
        let item_top = idx as f32 * item_h;
        let item_bottom = item_top + item_h;
        if item_top < self.scroll_offset {
            self.scroll_offset = item_top;
        } else if item_bottom > self.scroll_offset + viewport_h {
            self.scroll_offset = (item_bottom - viewport_h).max(0.0);
        }
        self.scroll_offset = self.scroll_offset.clamp(0.0, self.max_scroll);
    }

    fn refresh_hover_from_last_cursor(&mut self) {
        self.hovered_index = self
            .last_mouse_pos
            .and_then(|pos| self.enabled_option_at_point(pos));
    }

    fn select_and_close(&mut self, idx: usize, ctx: &mut Context<'_>) {
        if !self.is_enabled(idx) {
            return;
        }
        self.active_index = Some(idx);
        self.popup.commit_and_close(idx, ctx);
        if let Some(cb) = &self.on_change {
            cb(idx);
        }
    }

    fn handle_wheel(&mut self, event: &DeviceEvent, ctx: &mut Context<'_>) -> InputEffect {
        let current = ScrollOffset::new(0.0, self.scroll_offset);
        let max = ScrollOffset::new(0.0, self.max_scroll);
        match self
            .scroller
            .handle_wheel(current, max, ScrollAxis::Vertical, event, false, ctx)
        {
            WheelOutcome::Immediate(next) => {
                self.scroll_offset = next.y;
                self.refresh_hover_from_last_cursor();
                InputEffect::stop(Dirty::RENDER, self.active_capture())
            }
            WheelOutcome::SmoothActive => InputEffect::stop(Dirty::RENDER, self.active_capture()),
            WheelOutcome::Ignored | WheelOutcome::AtEdge | WheelOutcome::SmoothCancelled => {
                InputEffect::stop(Dirty::empty(), self.active_capture())
            }
        }
    }

    fn handle_mouse(
        &mut self,
        event: &DeviceEvent,
        mouse_event: Option<MouseInput>,
        ctx: &mut Context<'_>,
    ) -> InputEffect {
        if !self.last_open {
            return InputEffect::default();
        }
        if let Some(pos) = event.mouse_position() {
            self.last_mouse_pos = Some(pos);
        }
        if matches!(
            mouse_event,
            Some(MouseInput::Scroll { .. } | MouseInput::ScrollRaw { .. })
        ) {
            return self.handle_wheel(event, ctx);
        }

        match mouse_event {
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(_),
                button: MouseLogicalButton::Primary,
            }) => {
                let target = event
                    .mouse_position()
                    .and_then(|pos| self.enabled_option_at_point(pos));
                if let Some(idx) = target {
                    self.hovered_index = Some(idx);
                    self.pressed_index = Some(idx);
                    self.set_active(Some(idx));
                    InputEffect::stop(Dirty::RENDER, PointerCapture::Shared)
                } else {
                    // Stop propagation so clicking a disabled item or menu padding does not
                    // bubble to the backdrop and dismiss the menu.
                    InputEffect::stop(Dirty::empty(), PointerCapture::None)
                }
            }
            Some(MouseInput::Click {
                click_state: ElementState::Released(_),
                button: MouseLogicalButton::Primary,
            }) => {
                let Some(pressed) = self.pressed_index.take() else {
                    return InputEffect::stop(Dirty::empty(), PointerCapture::None);
                };
                let hovered = event
                    .mouse_position()
                    .and_then(|pos| self.enabled_option_at_point(pos));
                self.hovered_index = hovered;
                if hovered == Some(pressed) && self.is_enabled(pressed) {
                    self.select_and_close(pressed, ctx);
                }
                InputEffect::stop(Dirty::RENDER, PointerCapture::None)
            }
            None | Some(MouseInput::Moved { .. }) => {
                let next_hover = event
                    .mouse_position()
                    .and_then(|pos| self.enabled_option_at_point(pos));
                let dirty = if self.hovered_index != next_hover {
                    self.hovered_index = next_hover;
                    Dirty::RENDER
                } else {
                    Dirty::empty()
                };
                InputEffect::stop(dirty, self.active_capture())
            }
            _ => InputEffect::stop(Dirty::empty(), self.active_capture()),
        }
    }

    fn move_active(&mut self, next: Option<usize>) -> InputEffect {
        let changed = next != self.active_index;
        if next.is_some() {
            self.set_active(next);
            let vh = self.inner_viewport_height();
            self.scroll_active_into_view(vh);
        }
        let dirty = if changed {
            Dirty::RENDER
        } else {
            Dirty::empty()
        };
        InputEffect::stop(dirty, PointerCapture::None)
    }

    fn handle_keyboard(&mut self, key: &KeyInput, ctx: &mut Context<'_>) -> InputEffect {
        if !self.last_open
            || has_command_modifier(key)
            || !matches!(key.state(), ElementState::Pressed(_))
        {
            return InputEffect::default();
        }

        let logical = key.logical_key();
        match logical {
            Key::Named(NamedKey::ArrowDown) => {
                let prev = self.effective_active_index();
                self.move_active(next_enabled_option(&self.options, prev))
            }
            Key::Named(NamedKey::ArrowUp) => {
                let prev = self.effective_active_index();
                self.move_active(prev_enabled_option(&self.options, prev))
            }
            Key::Named(NamedKey::Home) => self.move_active(first_enabled_option(&self.options)),
            Key::Named(NamedKey::End) => self.move_active(last_enabled_option(&self.options)),
            k if is_confirm_key(k) => {
                if !key.is_repeat() {
                    if let Some(idx) = self.effective_active_index() {
                        self.select_and_close(idx, ctx);
                    } else {
                        self.popup.dismiss(ctx);
                    }
                }
                InputEffect::stop(Dirty::RENDER, PointerCapture::None)
            }
            Key::Named(NamedKey::Escape) => {
                if !key.is_repeat() {
                    self.popup.dismiss(ctx);
                }
                InputEffect::stop(Dirty::RENDER, PointerCapture::None)
            }
            _ => InputEffect::default(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_option_row(
        &self,
        style: &SelectStyle,
        idx: usize,
        opt: &ChoiceOption,
        pad: f32,
        inner_w: f32,
        item_h: f32,
        item_pad_x: f32,
        item_radius: f32,
        check_x: f32,
        text_avail_w: f32,
        inner_clip: Option<&Mask>,
        ctx: &mut Context<'_>,
        draw: &mut Draw,
    ) {
        let row_y = pad + idx as f32 * item_h - self.scroll_offset;
        let is_selected = self.selected == Some(idx);
        let is_active = !opt.disabled && self.active_index == Some(idx);
        let is_hovered = !opt.disabled && self.hovered_index == Some(idx);

        let row_bg = if opt.disabled {
            Color::TRANSPARENT
        } else if is_selected {
            style.item_selected_bg
        } else if is_hovered || is_active {
            style.item_hover_bg
        } else {
            Color::TRANSPARENT
        };

        let needs_active_ring =
            is_active && is_selected && !style.focus_border_color.is_transparent();
        if !row_bg.is_transparent() || needs_active_ring {
            let border_w = if needs_active_ring {
                FOCUS_RING_WIDTH
            } else {
                0.0
            };
            let row_shape = rounded_box_shape(
                item_radius,
                row_bg,
                border_w,
                style.focus_border_color,
            );
            paint_visual_at_masked(
                &row_shape,
                Bounds::xy(inner_w, item_h),
                [pad, row_y],
                inner_clip,
                ctx,
                draw,
            );
        }

        let label_color = if opt.disabled {
            style.item_disabled_text
        } else if is_selected {
            style.item_selected_text
        } else {
            style.text_color
        };
        paint_single_line_label(
            &opt.label,
            style.font_size,
            label_color,
            [pad + item_pad_x, row_y],
            text_avail_w,
            item_h,
            inner_clip,
            ctx,
            draw,
        );

        let check_color = if opt.disabled {
            style.item_disabled_text
        } else {
            style.check_color
        };
        if is_selected
            && !check_color.is_transparent()
            && let Some(mut check_paint) = build_checkmark_paint(
                CHECK_BOX_SIZE,
                [check_x, row_y + ((item_h - CHECK_BOX_SIZE) * 0.5).max(0.0)],
                check_color,
                ctx,
            )
        {
            check_paint.mask = inner_clip.cloned();
            draw.color.push(check_paint);
        }
    }
}

impl SelectMenuWidget {
    fn update(&mut self, view: &SelectMenu) -> Dirty {
        // Preserve `self.popup` created at mount so open state survives `View` rebuilds.
        let layout_changed = self.last_open
            && (self.options != view.options
                || sanitize_non_negative(self.style.menu_padding)
                    != sanitize_non_negative(view.style.menu_padding)
                || sanitize_non_negative(self.style.menu_max_height)
                    != sanitize_non_negative(view.style.menu_max_height)
                || sanitize_non_negative(self.style.item_height)
                    != sanitize_non_negative(view.style.item_height)
                || sanitize_non_negative(self.style.item_padding_x)
                    != sanitize_non_negative(view.style.item_padding_x)
                || sanitize_non_negative(self.style.font_size)
                    != sanitize_non_negative(view.style.font_size));

        let render_changed = self.last_open
            && (layout_changed
                || self.selected != view.selected
                || self.style != view.style
                || self.explicit_palette != view.explicit_palette);

        self.options = Arc::clone(&view.options);
        self.selected = view.selected;
        self.style = view.style;
        self.explicit_palette = view.explicit_palette;
        self.scroller.set_override(view.smooth_scroll);
        self.on_change = view.on_change.clone();

        if self.hovered_index.is_some_and(|i| !self.is_enabled(i)) {
            self.hovered_index = None;
        }
        if self.pressed_index.is_some_and(|i| !self.is_enabled(i)) {
            self.pressed_index = None;
        }
        if self.active_index.is_some_and(|i| !self.is_enabled(i)) {
            let next = sanitize_active_index(&self.options, None, self.selected);
            self.set_active(next);
        }

        super::super::dirty_flags(layout_changed, render_changed)
    }
}

impl Widget for SelectMenuWidget {
    type V = SelectMenu;

    fn poll(&mut self, state: WidgetState, mut pass: TreeContext<'_>) -> PollEffect {
        let ctx = &mut pass.context();
        let (open, shared_active, take_focus) = self.popup.poll_menu();

        let mut extra_dirty = Dirty::empty();
        if open != self.last_open {
            self.last_open = open;
            self.hovered_index = None;
            self.pressed_index = None;
            if open {
                self.active_index =
                    sanitize_active_index(&self.options, shared_active, self.selected);
                self.pending_scroll_to_active = true;
            } else {
                self.scroll_offset = 0.0;
                self.max_scroll = 0.0;
                self.scroller.cancel();
                self.last_mouse_pos = None;
                self.pending_scroll_to_active = false;
            }
            extra_dirty |= Dirty::LAYOUT | Dirty::RENDER;
        } else if open && self.active_index != shared_active {
            self.active_index = sanitize_active_index(&self.options, shared_active, self.selected);
            extra_dirty |= Dirty::RENDER;
        }

        if take_focus {
            ctx.request_focus();
        }

        if open {
            extra_dirty |= layout_font_changes(&mut self.font_version, ctx);
        }

        let next_poll = if !state.declared {
            self.scroller.cancel();
            self.last_mouse_pos = None;
            NextPoll::Wait
        } else if open && self.scroller.is_animating() {
            let (next_offset, scroll_poll) = self.scroller.poll_step(
                ScrollOffset::new(0.0, self.scroll_offset),
                ScrollOffset::new(0.0, self.max_scroll),
                ScrollAxis::Vertical,
                ctx,
            );
            if let Some(next) = next_offset {
                self.scroll_offset = next.y;
                self.refresh_hover_from_last_cursor();
                extra_dirty |= Dirty::RENDER;
            }
            scroll_poll
        } else {
            NextPoll::Wait
        };

        state.effect(extra_dirty, next_poll)
    }

    fn measure(
        &self,
        constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        if !self.last_open {
            return Measured::default();
        }

        let [cx_min, cx_max] = sanitize_range(constraints.x);
        let [cy_min, cy_max] = sanitize_range(constraints.y);

        let pad = self.menu_padding();
        let item_h = self.item_height();
        let item_pad_x = sanitize_non_negative(self.style.item_padding_x);
        let max_h = sanitize_non_negative(self.style.menu_max_height);

        let text_style = select_text_style(self.style.font_size, self.style.text_color);
        let mut max_label_w = 0.0_f32;
        if !self.options.is_empty() {
            let engine = ctx.get_or_init_resource(TextEngine::new);
            for opt in self.options.iter() {
                if !opt.label.is_empty() {
                    let w = measure_single_line_text(&engine, &opt.label, &text_style)[0];
                    max_label_w = max_label_w.max(w);
                }
            }
        }

        let row_chrome = 2.0 * item_pad_x + CHECK_GAP + CHECK_BOX_SIZE;
        let natural_w = 2.0 * pad + max_label_w + row_chrome;
        let pref_w = if cx_max.is_finite() {
            natural_w.clamp(cx_min.min(cx_max), cx_max)
        } else {
            natural_w.max(cx_min)
        };
        let min_w = cx_min.min(cx_max);

        let total_items_h = self.options.len() as f32 * item_h;
        let natural_h = 2.0 * pad + total_items_h;
        let capped_h = if max_h > 0.0 {
            natural_h.min(max_h)
        } else {
            natural_h
        };
        let pref_h = if cy_max.is_finite() {
            capped_h.clamp(cy_min.min(cy_max), cy_max)
        } else {
            capped_h.max(cy_min)
        };

        sanitize_measured(
            Bounds::xy(min_w, pref_h),
            Bounds::xy(pref_w, pref_h),
            Bounds::xy(Constraints::UNBOUNDED, capped_h),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        _children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        if !self.last_open {
            self.menu_bounds = Bounds::default();
            self.max_scroll = 0.0;
            self.scroll_offset = 0.0;
            return LayoutEffect::Unchanged;
        }

        let engine = ctx.get_or_init_resource(TextEngine::new);
        self.font_version = Some(engine.version());

        let clean = sanitize_bounds(bounds);
        let prev_offset = self.scroll_offset;
        self.menu_bounds = clean;

        let pad = self.menu_padding();
        let item_h = self.item_height();
        let viewport_inner_h = (clean.y - 2.0 * pad).max(0.0);
        let total_items_h = self.options.len() as f32 * item_h;
        self.max_scroll = (total_items_h - viewport_inner_h).max(0.0);

        if self.pending_scroll_to_active {
            self.pending_scroll_to_active = false;
            self.scroll_active_into_view(viewport_inner_h);
        }
        self.scroll_offset = self.scroll_offset.clamp(0.0, self.max_scroll);
        self.scroller.clamp_target(
            ScrollOffset::new(0.0, self.scroll_offset),
            ScrollOffset::new(0.0, self.max_scroll),
            ScrollAxis::Vertical,
        );

        if (self.scroll_offset - prev_offset).abs() > SCROLL_EPSILON {
            LayoutEffect::RenderChanged
        } else {
            LayoutEffect::Unchanged
        }
    }
}

impl WidgetInput for SelectMenuWidget {
    fn input(
        &mut self,
        _bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context<'_>,
    ) -> InputEffect {
        match event.event() {
            DeviceEventData::MouseInput {
                event: mouse_event, ..
            } => self.handle_mouse(event, *mouse_event, ctx),
            DeviceEventData::Keyboard(key) => self.handle_keyboard(key, ctx),
            _ => InputEffect::default(),
        }
    }

    fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
        match event {
            WidgetEvent::AppLifecycle(_) => Dirty::empty(),
            WidgetEvent::HoverChanged(presence) => {
                if !presence.is_within() {
                    self.last_mouse_pos = None;
                    if self.hovered_index.take().is_some() {
                        return Dirty::RENDER;
                    }
                }
                Dirty::empty()
            }
            WidgetEvent::CaptureLost => {
                if self.pressed_index.take().is_some() {
                    Dirty::RENDER
                } else {
                    Dirty::empty()
                }
            }
            WidgetEvent::PressedChanged(_) | WidgetEvent::FocusChanged { .. } => Dirty::empty(),
        }
    }

    fn input_policy(&self) -> InputPolicy {
        InputPolicy {
            hit: if self.last_open {
                HitPolicy::OPAQUE
            } else {
                HitPolicy::PASSTHROUGH
            },
            focus: if self.last_open {
                FocusPolicy::Focusable
            } else {
                FocusPolicy::None
            },
            ..Default::default()
        }
    }

    fn cursor(&self, _bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> Option<CursorIcon> {
        if !self.last_open {
            return None;
        }
        let pos = ray.intersect_xy()?;
        self.enabled_option_at_point(pos)
            .map(|_| CursorIcon::Pointer)
    }

    fn hit_bounds(&self, bounds: Bounds) -> Extent {
        Extent::xy(bounds)
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> Option<f32> {
        if !self.last_open {
            return None;
        }
        rect_hit_test(bounds, ray)
    }
}

impl WidgetRender for SelectMenuWidget {
    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        if !self.last_open || !has_positive_xy(bounds) {
            return draw;
        }

        let style = self.resolve_style(ctx);
        let radius = sanitize_non_negative(style.menu_radius);
        let border_w = sanitize_non_negative(style.menu_border_width);
        let pad = self.menu_padding();
        let item_h = self.item_height();
        let item_pad_x = sanitize_non_negative(style.item_padding_x);
        let item_radius = sanitize_non_negative(style.item_radius);

        rounded_box_shape(
            radius,
            style.menu_background,
            border_w,
            style.menu_border_color,
        )
        .paint(bounds, ctx, &mut PaintSink::new(&mut draw));

        let inner_w = (bounds.x - 2.0 * pad).max(0.0);
        let inner_h = (bounds.y - 2.0 * pad).max(0.0);
        if inner_w <= 0.0 || inner_h <= 0.0 || item_h <= 0.0 || self.options.is_empty() {
            return draw;
        }

        let inner_radius = (radius - pad).max(0.0);
        let inner_clip = ShapeStyle::rounded(inner_radius)
            .clip_mask(Bounds::xy(inner_w, inner_h), ctx)
            .map(|mut m| {
                m.transform = Matrix4::new_translation(&Vector3::new(pad, pad, 0.0)) * m.transform;
                m
            });

        let first_visible = (self.scroll_offset / item_h).floor().max(0.0) as usize;
        let last_visible = (((self.scroll_offset + inner_h) / item_h).ceil().max(0.0) as usize)
            .min(self.options.len());

        let check_x = pad + (inner_w - item_pad_x - CHECK_BOX_SIZE).max(item_pad_x);
        let text_avail_w = (inner_w - 2.0 * item_pad_x - CHECK_GAP - CHECK_BOX_SIZE).max(0.0);

        for (idx, opt) in self
            .options
            .iter()
            .enumerate()
            .skip(first_visible)
            .take(last_visible.saturating_sub(first_visible))
        {
            self.render_option_row(
                &style,
                idx,
                opt,
                pad,
                inner_w,
                item_h,
                item_pad_x,
                item_radius,
                check_x,
                text_avail_w,
                inner_clip.as_ref(),
                ctx,
                &mut draw,
            );
        }

        draw
    }
}
