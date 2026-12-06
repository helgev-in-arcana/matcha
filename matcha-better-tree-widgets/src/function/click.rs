//! Click and press-activation interaction wrapper ([`ClickArea`], [`ClickState`], and [`ClickEvent`]).
//!
//! `ClickArea` is a single-child wrapper (headless by default, or optionally decorated with
//! a state-driven [`ClickArea::visual`] and [`ClickArea::clip`]) that converts pointer
//! press/release gestures, long presses, and WAI-ARIA APG keyboard activation (`Enter` and
//! `Space`) into [`ClickEvent`] callbacks while forwarding hover, active, and focus transitions.
//!
//! To cooperate cleanly with nested [`super::DragArea`] widgets, `ClickArea` holds only
//! [`PointerCapture::Shared`] while pressed so a child drag gesture can upgrade to
//! [`PointerCapture::Exclusive`] and automatically cancel the pending click via
//! [`WidgetEvent::CaptureLost`].

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, FocusReason, HitPolicy,
    InputEffect, LayoutEffect, MeasureChildren, MouseRay, PointerCapture, Presence, Propagation,
    View, Widget, WidgetEvent,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};
use nalgebra::Matrix4;

use crate::model::{EmptyVisual, ShapeStyle, Visual};

use super::visual_slot::{VisualResolver, VisualSlot};
use super::{FocusChange, SharedCallback};

/// Interaction state passed to a [`ClickArea::visual`] resolver.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ClickState {
    /// `true` while the pointer is hovering over this `ClickArea` or any descendant.
    pub hovered: bool,
    /// `true` while pressed by the configured pointer button (with the pointer inside the
    /// hit region) or while the `Space` key is held on direct focus.
    pub pressed: bool,
    /// `true` while this `ClickArea` or any descendant holds keyboard focus.
    pub focused: bool,
    /// `true` while `focused` and focus originated from keyboard navigation.
    pub focus_visible: bool,
    /// `true` while this `ClickArea` is disabled.
    pub disabled: bool,
}

/// Payload emitted by [`ClickArea`] on click, long-press, or keyboard activation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClickEvent {
    /// Logical mouse button associated with the activation.
    pub button: MouseLogicalButton,
    /// Multi-click combo count (`1` for single click or keyboard activation).
    pub count: u32,
    /// Widget-local pointer position on the XY plane, or `None` for keyboard activation
    /// or when the pointer ray has no XY intersection.
    pub position: Option<[f32; 2]>,
}

/// Single-child wrapper that handles pointer clicks, long presses, hover/active/focus
/// observation, keyboard (`Enter` / `Space`) activation, and optional state-driven visuals.
///
/// When pairing with [`super::DragArea`] on the same element, place `DragArea` inside
/// `ClickArea` (e.g. `view.drag_area().threshold(...).click_area()`) so the inner drag
/// gesture can upgrade to exclusive capture and cancel the pending click cleanly.
#[derive(Clone)]
pub struct ClickArea<V: View, M: Visual = ShapeStyle, R: Visual = EmptyVisual> {
    child: V,
    hit_shape: Option<M>,
    visual: Option<VisualResolver<ClickState, R>>,
    clip: bool,
    button: MouseLogicalButton,
    disabled: bool,
    focus_policy: FocusPolicy,
    cursor: Option<CursorIcon>,
    on_click: Option<SharedCallback<ClickEvent>>,
    on_long_press: Option<SharedCallback<ClickEvent>>,
    on_hover_change: Option<SharedCallback<Presence>>,
    on_active_change: Option<SharedCallback<Presence>>,
    on_focus_change: Option<SharedCallback<FocusChange>>,
    key: Option<u64>,
    label: Option<String>,
}

impl<V: View> ClickArea<V, ShapeStyle, EmptyVisual> {
    /// Creates a `ClickArea` with a default rectangular hit shape covering its layout bounds
    /// (or the resolved [`Self::visual`] shape when one is attached).
    ///
    /// Defaults to [`MouseLogicalButton::Primary`], enabled (`disabled = false`),
    /// [`FocusPolicy::TabStop`], and [`CursorIcon::Pointer`].
    #[must_use]
    pub fn new(child: V) -> Self {
        Self {
            child,
            hit_shape: None,
            visual: None,
            clip: false,
            button: MouseLogicalButton::Primary,
            disabled: false,
            focus_policy: FocusPolicy::TabStop,
            cursor: Some(CursorIcon::Pointer),
            on_click: None,
            on_long_press: None,
            on_hover_change: None,
            on_active_change: None,
            on_focus_change: None,
            key: None,
            label: None,
        }
    }
}

impl<V: View, M: Visual> ClickArea<V, M, EmptyVisual> {
    /// Creates a `ClickArea` whose pointer hit region is explicitly defined by `hit_shape`.
    #[must_use]
    pub fn with_hit_shape(child: V, hit_shape: M) -> Self {
        Self {
            child,
            hit_shape: Some(hit_shape),
            visual: None,
            clip: false,
            button: MouseLogicalButton::Primary,
            disabled: false,
            focus_policy: FocusPolicy::TabStop,
            cursor: Some(CursorIcon::Pointer),
            on_click: None,
            on_long_press: None,
            on_hover_change: None,
            on_active_change: None,
            on_focus_change: None,
            key: None,
            label: None,
        }
    }
}

impl<V: View, M: Visual, R: Visual> ClickArea<V, M, R> {
    /// Attaches a state-driven [`Visual`] resolver painted behind the child.
    ///
    /// When no explicit hit shape was set via [`ClickArea::with_hit_shape`], the resolved
    /// visual also defines the pointer hit-test shape and optional clip mask. If the visual
    /// changes shape geometry on hover, specify a stable explicit [`ClickArea::with_hit_shape`]
    /// to avoid boundary flicker.
    #[must_use]
    pub fn visual<R2: Visual>(
        self,
        resolver: impl Fn(ClickState) -> R2 + utils::MaybeSendSync + 'static,
    ) -> ClickArea<V, M, R2> {
        ClickArea {
            child: self.child,
            hit_shape: self.hit_shape,
            visual: Some(Arc::new(resolver)),
            clip: self.clip,
            button: self.button,
            disabled: self.disabled,
            focus_policy: self.focus_policy,
            cursor: self.cursor,
            on_click: self.on_click,
            on_long_press: self.on_long_press,
            on_hover_change: self.on_hover_change,
            on_active_change: self.on_active_change,
            on_focus_change: self.on_focus_change,
            key: self.key,
            label: self.label,
        }
    }

    /// Controls whether the child subtree and pointer hit-testing are clipped to the active
    /// shape (`hit_shape`, else resolved `visual`, else layout bounding rectangle).
    #[must_use]
    pub fn clip(mut self, clip: bool) -> Self {
        self.clip = clip;
        self
    }

    /// Selects which logical mouse button activates this `ClickArea`.
    #[must_use]
    pub fn button(mut self, button: MouseLogicalButton) -> Self {
        self.button = button;
        self
    }

    /// Disables pointer clicks, keyboard activation, cursor override, and focusability.
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    /// Sets the keyboard focus policy used while enabled.
    #[must_use]
    pub fn focus_policy(mut self, focus_policy: FocusPolicy) -> Self {
        self.focus_policy = focus_policy;
        self
    }

    /// Sets the declarative cursor icon shown when hovered while enabled.
    #[must_use]
    pub fn cursor(mut self, cursor: Option<CursorIcon>) -> Self {
        self.cursor = cursor;
        self
    }

    /// Registers a handler invoked when a click or keyboard activation completes.
    #[must_use]
    pub fn on_click(mut self, handler: impl Fn(ClickEvent) + utils::MaybeSendSync + 'static) -> Self {
        self.on_click = Some(Arc::new(handler));
        self
    }

    /// Registers a handler invoked when a long press is detected inside the hit shape.
    #[must_use]
    pub fn on_long_press(
        mut self,
        handler: impl Fn(ClickEvent) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_long_press = Some(Arc::new(handler));
        self
    }

    /// Registers a handler invoked whenever hover [`Presence`] changes.
    #[must_use]
    pub fn on_hover_change(
        mut self,
        handler: impl Fn(Presence) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_hover_change = Some(Arc::new(handler));
        self
    }

    /// Registers a handler invoked whenever pointer-active [`Presence`] changes.
    #[must_use]
    pub fn on_active_change(
        mut self,
        handler: impl Fn(Presence) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_active_change = Some(Arc::new(handler));
        self
    }

    /// Registers a handler invoked whenever keyboard focus changes.
    #[must_use]
    pub fn on_focus_change(
        mut self,
        handler: impl Fn(FocusChange) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_focus_change = Some(Arc::new(handler));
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

impl<V: View + fmt::Debug, M: Visual + fmt::Debug, R: Visual> fmt::Debug for ClickArea<V, M, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClickArea")
            .field("child", &self.child)
            .field("hit_shape", &self.hit_shape)
            .field("has_visual", &self.visual.is_some())
            .field("clip", &self.clip)
            .field("button", &self.button)
            .field("disabled", &self.disabled)
            .field("focus_policy", &self.focus_policy)
            .field("cursor", &self.cursor)
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl<V: View, M: Visual, R: Visual> View for ClickArea<V, M, R> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        let initial_state = ClickState {
            disabled: self.disabled,
            ..ClickState::default()
        };
        ClickAreaWidget::<V, M, R> {
            hit_shape: self.hit_shape.clone(),
            visual: VisualSlot::build(self.visual.clone(), initial_state),
            clip: self.clip,
            button: self.button,
            disabled: self.disabled,
            focus_policy: self.focus_policy,
            cursor: self.cursor,
            on_click: self.on_click.clone(),
            on_long_press: self.on_long_press.clone(),
            on_hover_change: self.on_hover_change.clone(),
            on_active_change: self.on_active_change.clone(),
            on_focus_change: self.on_focus_change.clone(),
            hover_presence: Presence::None,
            press_count: None,
            pointer_inside_while_pressed: false,
            focus_presence: Presence::None,
            focus_reason: None,
            space_pressed: false,
            _marker: PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.child);
    }
}

struct ClickAreaWidget<V: View, M: Visual, R: Visual> {
    hit_shape: Option<M>,
    visual: VisualSlot<ClickState, R>,
    clip: bool,
    button: MouseLogicalButton,
    disabled: bool,
    focus_policy: FocusPolicy,
    cursor: Option<CursorIcon>,
    on_click: Option<SharedCallback<ClickEvent>>,
    on_long_press: Option<SharedCallback<ClickEvent>>,
    on_hover_change: Option<SharedCallback<Presence>>,
    on_active_change: Option<SharedCallback<Presence>>,
    on_focus_change: Option<SharedCallback<FocusChange>>,
    hover_presence: Presence,
    press_count: Option<u32>,
    pointer_inside_while_pressed: bool,
    focus_presence: Presence,
    focus_reason: Option<FocusReason>,
    space_pressed: bool,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View, M: Visual, R: Visual> ClickAreaWidget<V, M, R> {
    fn current_state(&self) -> ClickState {
        if self.disabled {
            return ClickState {
                hovered: false,
                pressed: false,
                focused: false,
                focus_visible: false,
                disabled: true,
            };
        }
        let focused = self.focus_presence.is_within();
        ClickState {
            hovered: self.hover_presence.is_within(),
            pressed: self.space_pressed
                || (self.press_count.is_some() && self.pointer_inside_while_pressed),
            focused,
            focus_visible: focused && matches!(self.focus_reason, Some(FocusReason::Keyboard)),
            disabled: false,
        }
    }

    fn handle_mouse(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        mouse_event: Option<MouseInput>,
        ctx: &mut Context<'_>,
    ) -> InputEffect {
        match mouse_event {
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(count),
                button,
            }) if button == self.button => {
                if self.disabled
                    || !event
                        .mouse_ray()
                        .is_some_and(|ray| self.hit_test(bounds, ray, ctx))
                {
                    return InputEffect::default();
                }
                self.press_count = Some(count);
                self.pointer_inside_while_pressed = true;
                let dirty = self.visual.sync_state(self.current_state());
                InputEffect {
                    dirty,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::Shared,
                }
            }
            Some(MouseInput::Click {
                click_state: ElementState::LongPressed(count),
                button,
            }) if button == self.button => {
                if self.disabled || self.press_count.is_none() {
                    return InputEffect::default();
                }
                if event
                    .mouse_ray()
                    .is_some_and(|ray| self.hit_test(bounds, ray, ctx))
                    && let Some(cb) = &self.on_long_press
                {
                    cb(ClickEvent {
                        button: self.button,
                        count,
                        position: event.mouse_position(),
                    });
                }
                InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture: PointerCapture::Shared,
                }
            }
            Some(MouseInput::Click {
                click_state: ElementState::Released(count),
                button,
            }) if button == self.button => {
                let Some(pressed_count) = self.press_count.take() else {
                    return InputEffect::default();
                };
                let hit = !self.disabled
                    && event
                        .mouse_ray()
                        .is_some_and(|ray| self.hit_test(bounds, ray, ctx));
                self.pointer_inside_while_pressed = false;
                let dirty = self.visual.sync_state(self.current_state());
                if hit && let Some(cb) = &self.on_click {
                    let resolved_count = if count > 0 { count } else { pressed_count };
                    cb(ClickEvent {
                        button: self.button,
                        count: resolved_count,
                        position: event.mouse_position(),
                    });
                }
                InputEffect {
                    dirty,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            _ => {
                if self.press_count.is_some() && !self.disabled {
                    let dirty = if matches!(mouse_event, None | Some(MouseInput::Moved { .. })) {
                        let inside = event
                            .mouse_ray()
                            .is_some_and(|ray| self.hit_test(bounds, ray, ctx));
                        if self.pointer_inside_while_pressed != inside {
                            self.pointer_inside_while_pressed = inside;
                            self.visual.sync_state(self.current_state())
                        } else {
                            Dirty::empty()
                        }
                    } else {
                        Dirty::empty()
                    };
                    InputEffect {
                        dirty,
                        propagation: Propagation::Continue,
                        capture: PointerCapture::Shared,
                    }
                } else {
                    InputEffect::default()
                }
            }
        }
    }

    fn handle_keyboard(&mut self, key: &KeyInput) -> InputEffect {
        if self.disabled || !self.focus_presence.is_direct() {
            return InputEffect::default();
        }
        let no_cmd_mods = !key.ctrl_held() && !key.alt_held() && !key.super_held();
        match key.logical_key() {
            Key::Named(NamedKey::Enter) => {
                if matches!(key.state(), ElementState::Pressed(_)) && no_cmd_mods {
                    if !key.is_repeat()
                        && let Some(cb) = &self.on_click
                    {
                        cb(ClickEvent {
                            button: self.button,
                            count: 1,
                            position: None,
                        });
                    }
                    return InputEffect {
                        dirty: Dirty::empty(),
                        propagation: Propagation::Stop,
                        capture: PointerCapture::None,
                    };
                }
            }
            Key::Character(text) if text == " " => match key.state() {
                ElementState::Pressed(_) => {
                    if !key.is_repeat() && no_cmd_mods {
                        self.space_pressed = true;
                        let dirty = self.visual.sync_state(self.current_state());
                        return InputEffect {
                            dirty,
                            propagation: Propagation::Stop,
                            capture: PointerCapture::None,
                        };
                    } else if self.space_pressed {
                        return InputEffect {
                            dirty: Dirty::empty(),
                            propagation: Propagation::Stop,
                            capture: PointerCapture::None,
                        };
                    }
                }
                ElementState::Released(_) if self.space_pressed => {
                    self.space_pressed = false;
                    let dirty = self.visual.sync_state(self.current_state());
                    if let Some(cb) = &self.on_click {
                        cb(ClickEvent {
                            button: self.button,
                            count: 1,
                            position: None,
                        });
                    }
                    return InputEffect {
                        dirty,
                        propagation: Propagation::Stop,
                        capture: PointerCapture::None,
                    };
                }
                _ => {}
            },
            _ => {}
        }
        InputEffect::default()
    }
}

impl<V: View, M: Visual, R: Visual> Widget for ClickAreaWidget<V, M, R> {
    type V = ClickArea<V, M, R>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let clip_changed = self.clip != view.clip || (view.clip && self.hit_shape != view.hit_shape);
        if !self.disabled && view.disabled {
            self.press_count = None;
            self.pointer_inside_while_pressed = false;
            self.space_pressed = false;
        }
        if self.button != view.button {
            self.press_count = None;
            self.pointer_inside_while_pressed = false;
        }
        self.hit_shape = view.hit_shape.clone();
        self.clip = view.clip;
        self.button = view.button;
        self.disabled = view.disabled;
        self.focus_policy = view.focus_policy;
        self.cursor = view.cursor;
        self.on_click = view.on_click.clone();
        self.on_long_press = view.on_long_press.clone();
        self.on_hover_change = view.on_hover_change.clone();
        self.on_active_change = view.on_active_change.clone();
        self.on_focus_change = view.on_focus_change.clone();
        let visual_dirty = self
            .visual
            .sync_resolver(view.visual.clone(), self.current_state());
        if clip_changed {
            visual_dirty | Dirty::RENDER
        } else {
            visual_dirty
        }
    }

    fn input(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context<'_>,
    ) -> InputEffect {
        match event.event() {
            DeviceEventData::MouseInput {
                event: mouse_event, ..
            } => self.handle_mouse(bounds, event, *mouse_event, ctx),
            DeviceEventData::Keyboard(key) => self.handle_keyboard(key),
            _ => InputEffect::default(),
        }
    }

    fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
        match event {
            WidgetEvent::HoverChanged(presence) => {
                self.hover_presence = presence;
                if let Some(cb) = &self.on_hover_change {
                    cb(presence);
                }
                self.visual.sync_state(self.current_state())
            }
            WidgetEvent::ActiveChanged(presence) => {
                if let Some(cb) = &self.on_active_change {
                    cb(presence);
                }
                Dirty::empty()
            }
            WidgetEvent::FocusChanged { presence, reason } => {
                self.focus_presence = presence;
                self.focus_reason = if presence.is_within() {
                    Some(reason)
                } else {
                    None
                };
                if !presence.is_direct() {
                    self.space_pressed = false;
                }
                if let Some(cb) = &self.on_focus_change {
                    cb(FocusChange::new(presence, reason));
                }
                self.visual.sync_state(self.current_state())
            }
            WidgetEvent::CaptureLost => {
                self.press_count = None;
                self.pointer_inside_while_pressed = false;
                self.visual.sync_state(self.current_state())
            }
        }
    }

    fn hit_policy(&self) -> HitPolicy {
        if self.clip {
            HitPolicy::CLIP_OPAQUE
        } else {
            HitPolicy::OPAQUE
        }
    }

    fn focus_policy(&self) -> FocusPolicy {
        if self.disabled {
            FocusPolicy::None
        } else {
            self.focus_policy
        }
    }

    fn cursor(&self, _bounds: Bounds, _ray: MouseRay, _ctx: &mut Context<'_>) -> Option<CursorIcon> {
        if self.disabled { None } else { self.cursor }
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> bool {
        self.visual
            .hit_test_with(self.hit_shape.as_ref(), bounds, ray, ctx)
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let mut active_m = None;
        children.for_each(|_, mut child| {
            let m = child.measure(constraints, ctx);
            if active_m.is_none() {
                active_m = Some(m);
            }
        });
        active_m.unwrap_or_default()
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

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        self.visual
            .render_with(self.hit_shape.as_ref(), self.clip, bounds, ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::pass::{input, layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::widget::FocusReason;
    use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
    use matcha_window::event::device_event::{
        Code, DeviceEventState, KeyboardState, Location, Modifiers,
    };
    use nalgebra::Vector3;

    use crate::function::{DragArea, DragEvent};

    #[derive(Clone)]
    struct Leaf {
        measured: Measured,
        focus_policy: FocusPolicy,
        hit_policy: HitPolicy,
    }

    impl Leaf {
        fn fixed(w: f32, h: f32) -> Self {
            Self {
                measured: Measured::exact(Bounds::xy(w, h)),
                focus_policy: FocusPolicy::None,
                hit_policy: HitPolicy::PASSTHROUGH,
            }
        }
    }

    impl View for Leaf {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            self.clone()
        }
    }

    impl Widget for Leaf {
        type V = Self;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            self.measured = view.measured;
            self.focus_policy = view.focus_policy;
            self.hit_policy = view.hit_policy;
            Dirty::empty()
        }

        fn hit_policy(&self) -> HitPolicy {
            self.hit_policy
        }

        fn focus_policy(&self) -> FocusPolicy {
            self.focus_policy
        }

        fn measure(
            &self,
            _constraints: Constraints,
            _children: MeasureChildren<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> Measured {
            self.measured
        }

        fn layout(
            &mut self,
            _bounds: Bounds,
            _children: Children<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            LayoutEffect::Unchanged
        }

        fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    /// Minimal test container placing its child at a fixed offset and size.
    struct PlacedBox<V: View> {
        offset: [f32; 2],
        child_size: Bounds,
        child: V,
    }

    impl<V: View> View for PlacedBox<V> {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            PlacedBoxWidget::<V> {
                offset: self.offset,
                child_size: self.child_size,
                _marker: PhantomData,
            }
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            children.child(&self.child);
        }
    }

    struct PlacedBoxWidget<V: View> {
        offset: [f32; 2],
        child_size: Bounds,
        _marker: PhantomData<fn() -> V>,
    }

    impl<V: View> Widget for PlacedBoxWidget<V> {
        type V = PlacedBox<V>;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            if self.offset != view.offset || self.child_size != view.child_size {
                self.offset = view.offset;
                self.child_size = view.child_size;
                Dirty::LAYOUT
            } else {
                Dirty::empty()
            }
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
            _bounds: Bounds,
            mut children: Children<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            children.for_each(|_, mut child| {
                child.layout(
                    Position {
                        bounds: self.child_size,
                        affine: Matrix4::new_translation(&Vector3::new(
                            self.offset[0],
                            self.offset[1],
                            0.0,
                        )),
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

    struct MeasureProbe<V: View> {
        observed: Arc<Mutex<Option<Measured>>>,
        child: V,
    }

    impl<V: View> View for MeasureProbe<V> {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            MeasureProbeWidget::<V> {
                observed: Arc::clone(&self.observed),
                _marker: PhantomData,
            }
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            children.child(&self.child);
        }
    }

    struct MeasureProbeWidget<V: View> {
        observed: Arc<Mutex<Option<Measured>>>,
        _marker: PhantomData<fn() -> V>,
    }

    impl<V: View> Widget for MeasureProbeWidget<V> {
        type V = MeasureProbe<V>;

        fn update(&mut self, _view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            Dirty::empty()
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
            *self.observed.lock().expect("probe lock") = Some(out);
            out
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            mut children: Children<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            children.for_each(|_, mut child| {
                let m = child.measure(Constraints::from_max_bounds(bounds), ctx);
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

        fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    fn move_mouse(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        pos: [f32; 2],
        env: FrameEnv,
        services: &mut Services,
    ) {
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position: pos }),
            }))
            .expect("move event");
        let _ = input::input(tree, &ev, env, services);
    }

    fn press_mouse(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        button: PhysicalMouseButton,
        env: FrameEnv,
        services: &mut Services,
    ) {
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Pressed(0),
                    button,
                }),
            }))
            .expect("press event");
        let _ = input::input(tree, &ev, env, services);
    }

    fn release_mouse(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        button: PhysicalMouseButton,
        env: FrameEnv,
        services: &mut Services,
    ) {
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Released(0),
                    button,
                }),
            }))
            .expect("release event");
        let _ = input::input(tree, &ev, env, services);
    }

    fn key_event(
        logical_key: Key,
        state: ElementState,
        repeat: bool,
        modifiers: Modifiers,
    ) -> DeviceEvent {
        let mut snapshot = KeyboardState::new();
        snapshot.modifiers_changed(modifiers);
        DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
            physical_key: Code::Unidentified,
            logical_key,
            text: None,
            location: Location::Standard,
            state,
            repeat,
            snapshot,
        }))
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

    #[test]
    fn click_area_basic_click_hover_active_cursor_headless_and_measured_z() {
        let clicks = Arc::new(Mutex::new(Vec::new()));
        let hovers = Arc::new(Mutex::new(Vec::new()));
        let actives = Arc::new(Mutex::new(Vec::new()));
        let observed_m = Arc::new(Mutex::new(None));

        let child_m = Measured::new(
            Bounds::new(10.0, 20.0, 1.0),
            Bounds::new(40.0, 30.0, 2.0),
            Bounds::new(80.0, 60.0, 3.0),
        );
        let clicks_c = Arc::clone(&clicks);
        let hovers_c = Arc::clone(&hovers);
        let actives_c = Arc::clone(&actives);

        let area = ClickArea::new(Leaf {
            measured: child_m,
            focus_policy: FocusPolicy::None,
            hit_policy: HitPolicy::PASSTHROUGH,
        })
        .on_click(move |ev| clicks_c.lock().expect("clicks lock").push(ev))
        .on_hover_change(move |p| hovers_c.lock().expect("hovers lock").push(p))
        .on_active_change(move |p| actives_c.lock().expect("actives lock").push(p))
        .key(7)
        .label("primary-btn");

        assert_eq!(View::key(&area), Some(7));
        assert_eq!(View::label(&area), Some("primary-btn"));

        let root = MeasureProbe {
            observed: Arc::clone(&observed_m),
            child: area,
        };
        let (mut tree, mut services, env) = setup_tree(&root, Bounds::new(100.0, 50.0, 4.0));

        assert_eq!(*observed_m.lock().expect("probe lock"), Some(child_m));
        let scene = render::render(&mut tree, env, &mut services).expect("render");
        assert!(scene.phases[0].objects.is_empty());

        let mut device = DeviceEventState::default();
        move_mouse(&mut device, &mut tree, [25.0, 15.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Pointer);
        assert_eq!(*hovers.lock().expect("hovers"), vec![Presence::Direct]);

        press_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        assert_eq!(*actives.lock().expect("actives"), vec![Presence::Direct]);

        release_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        assert_eq!(
            *actives.lock().expect("actives"),
            vec![Presence::Direct, Presence::None]
        );
        assert_eq!(
            *clicks.lock().expect("clicks"),
            vec![ClickEvent {
                button: MouseLogicalButton::Primary,
                count: 1,
                position: Some([25.0, 15.0]),
            }]
        );

        // Callback-only update must not mark layout or render dirty.
        let layout_count = Arc::new(Mutex::new(0usize));
        let layout_count_c = Arc::clone(&layout_count);

        let updated = MeasureProbe {
            observed: Arc::clone(&observed_m),
            child: ClickArea::new(Leaf {
                measured: child_m,
                focus_policy: FocusPolicy::None,
                hit_policy: HitPolicy::PASSTHROUGH,
            })
            .on_click(move |_| *layout_count_c.lock().expect("count") += 1)
            .key(7)
            .label("primary-btn"),
        };
        *observed_m.lock().expect("probe lock") = None;
        tree.update(&updated, env, &mut services);
        layout::layout(&mut tree, Bounds::new(100.0, 50.0, 4.0), env, &mut services);
        assert_eq!(*observed_m.lock().expect("probe lock"), None);
        // Updated callback is now wired and active.
        press_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        release_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        assert_eq!(*layout_count.lock().expect("count"), 1);
    }

    #[test]
    fn click_area_release_outside_bounds_does_not_fire_click() {
        let clicks = Arc::new(Mutex::new(Vec::new()));
        let clicks_c = Arc::clone(&clicks);
        let view = PlacedBox {
            offset: [10.0, 10.0],
            child_size: Bounds::xy(50.0, 50.0),
            child: ClickArea::new(Leaf::fixed(50.0, 50.0))
                .on_click(move |ev| clicks_c.lock().expect("clicks").push(ev)),
        };
        let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(200.0, 200.0));
        let mut device = DeviceEventState::default();

        move_mouse(&mut device, &mut tree, [25.0, 25.0], env, &mut services);
        press_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        move_mouse(&mut device, &mut tree, [150.0, 150.0], env, &mut services);
        release_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        assert!(clicks.lock().expect("clicks").is_empty());

        // Subsequent click inside (with fresh device state so combo count resets) still works.
        let mut device = DeviceEventState::default();
        move_mouse(&mut device, &mut tree, [30.0, 35.0], env, &mut services);
        press_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        release_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        assert_eq!(
            *clicks.lock().expect("clicks"),
            vec![ClickEvent {
                button: MouseLogicalButton::Primary,
                count: 1,
                position: Some([20.0, 25.0]),
            }]
        );
    }

    #[test]
    fn click_area_respects_custom_hit_shape_and_button_filter() {
        let clicks = Arc::new(Mutex::new(Vec::new()));
        let clicks_c = Arc::clone(&clicks);
        let view = ClickArea::with_hit_shape(Leaf::fixed(100.0, 100.0), ShapeStyle::circle())
            .button(MouseLogicalButton::Secondary)
            .on_click(move |ev| clicks_c.lock().expect("clicks").push(ev));
        let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(100.0, 100.0));
        let mut device = DeviceEventState::default();

        // Corner lies outside the inscribed circle.
        move_mouse(&mut device, &mut tree, [2.0, 2.0], env, &mut services);
        press_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Right,
            env,
            &mut services,
        );
        release_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Right,
            env,
            &mut services,
        );
        assert!(clicks.lock().expect("clicks").is_empty());

        // Center with wrong button (Primary) is ignored.
        move_mouse(&mut device, &mut tree, [50.0, 50.0], env, &mut services);
        press_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        release_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        assert!(clicks.lock().expect("clicks").is_empty());

        // Center with Secondary fires (fresh device state so previous missed click does not combo).
        let mut device = DeviceEventState::default();
        move_mouse(&mut device, &mut tree, [50.0, 50.0], env, &mut services);
        press_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Right,
            env,
            &mut services,
        );
        release_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Right,
            env,
            &mut services,
        );
        assert_eq!(
            *clicks.lock().expect("clicks"),
            vec![ClickEvent {
                button: MouseLogicalButton::Secondary,
                count: 1,
                position: Some([50.0, 50.0]),
            }]
        );
    }

    #[test]
    fn click_area_long_press_fires_only_when_inside() {
        let long_presses = Arc::new(Mutex::new(Vec::new()));
        let lp_c = Arc::clone(&long_presses);
        let view = PlacedBox {
            offset: [10.0, 10.0],
            child_size: Bounds::xy(40.0, 40.0),
            child: ClickArea::new(Leaf::fixed(40.0, 40.0))
                .on_long_press(move |ev| lp_c.lock().expect("lp").push(ev)),
        };
        let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(100.0, 100.0));
        let mut device = DeviceEventState::default();

        move_mouse(&mut device, &mut tree, [25.0, 25.0], env, &mut services);
        press_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );

        let lp_inside = DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Click {
                click_state: ElementState::LongPressed(1),
                button: MouseLogicalButton::Primary,
            }),
        })
        .transform(Matrix4::new_translation(&Vector3::new(-25.0, -25.0, 0.0)));
        let _ = input::input(&mut tree, &lp_inside, env, &mut services);
        assert_eq!(
            *long_presses.lock().expect("lp"),
            vec![ClickEvent {
                button: MouseLogicalButton::Primary,
                count: 1,
                position: Some([15.0, 15.0]),
            }]
        );

        let lp_outside = DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Click {
                click_state: ElementState::LongPressed(1),
                button: MouseLogicalButton::Primary,
            }),
        })
        .transform(Matrix4::new_translation(&Vector3::new(-90.0, -90.0, 0.0)));
        let _ = input::input(&mut tree, &lp_outside, env, &mut services);
        assert_eq!(long_presses.lock().expect("lp").len(), 1);
    }

    #[test]
    fn nested_click_areas_do_not_double_fire() {
        let outer_clicks = Arc::new(Mutex::new(0usize));
        let inner_clicks = Arc::new(Mutex::new(0usize));
        let outer_c = Arc::clone(&outer_clicks);
        let inner_c = Arc::clone(&inner_clicks);

        let view = ClickArea::new(PlacedBox {
            offset: [10.0, 10.0],
            child_size: Bounds::xy(40.0, 40.0),
            child: ClickArea::new(Leaf::fixed(40.0, 40.0))
                .on_click(move |_| *inner_c.lock().expect("inner") += 1),
        })
        .on_click(move |_| *outer_c.lock().expect("outer") += 1);

        let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(100.0, 100.0));
        let mut device = DeviceEventState::default();

        // Clicking inside inner must fire ONLY inner.
        move_mouse(&mut device, &mut tree, [25.0, 25.0], env, &mut services);
        press_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        release_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        assert_eq!(*inner_clicks.lock().expect("inner"), 1);
        assert_eq!(*outer_clicks.lock().expect("outer"), 0);

        // Clicking in outer area outside inner fires ONLY outer.
        move_mouse(&mut device, &mut tree, [80.0, 80.0], env, &mut services);
        press_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        release_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        assert_eq!(*inner_clicks.lock().expect("inner"), 1);
        assert_eq!(*outer_clicks.lock().expect("outer"), 1);
    }

    #[test]
    fn click_area_wrapping_drag_area_click_vs_drag_upgrade_cancels_click() {
        let clicks = Arc::new(Mutex::new(0usize));
        let drag_starts = Arc::new(Mutex::new(Vec::<DragEvent>::new()));
        let drag_moves = Arc::new(Mutex::new(Vec::<DragEvent>::new()));
        let drag_ends = Arc::new(Mutex::new(Vec::<DragEvent>::new()));

        let clicks_c = Arc::clone(&clicks);
        let starts_c = Arc::clone(&drag_starts);
        let moves_c = Arc::clone(&drag_moves);
        let ends_c = Arc::clone(&drag_ends);

        let view = ClickArea::new(
            DragArea::new(Leaf::fixed(100.0, 100.0))
                .threshold(10.0)
                .on_drag_start(move |ev| starts_c.lock().expect("starts").push(ev))
                .on_drag_move(move |ev| moves_c.lock().expect("moves").push(ev))
                .on_drag_end(move |ev| ends_c.lock().expect("ends").push(ev)),
        )
        .on_click(move |_| *clicks_c.lock().expect("clicks") += 1);

        let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(100.0, 100.0));
        let mut device = DeviceEventState::default();

        // 1. Sub-threshold jitter + release => click completes, no drag.
        move_mouse(&mut device, &mut tree, [30.0, 30.0], env, &mut services);
        press_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        move_mouse(&mut device, &mut tree, [34.0, 32.0], env, &mut services);
        release_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        assert_eq!(*clicks.lock().expect("clicks"), 1);
        assert!(drag_starts.lock().expect("starts").is_empty());
        assert!(drag_ends.lock().expect("ends").is_empty());

        // 2. Move past threshold => DragArea upgrades to Exclusive, ClickArea gets CaptureLost.
        move_mouse(&mut device, &mut tree, [30.0, 30.0], env, &mut services);
        press_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        move_mouse(&mut device, &mut tree, [45.0, 30.0], env, &mut services);
        release_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        // Click count remains 1 (cancelled by drag upgrade!).
        assert_eq!(*clicks.lock().expect("clicks"), 1);
        assert_eq!(drag_starts.lock().expect("starts").len(), 1);
        assert_eq!(drag_moves.lock().expect("moves").len(), 1);
        assert_eq!(drag_ends.lock().expect("ends").len(), 1);
    }

    #[test]
    fn click_area_disabled_transition_resets_press_and_space_and_hides_cursor() {
        let clicks = Arc::new(Mutex::new(0usize));
        let make_view = |disabled: bool| {
            let clicks_c = Arc::clone(&clicks);
            ClickArea::new(Leaf::fixed(100.0, 100.0))
                .disabled(disabled)
                .on_click(move |_| *clicks_c.lock().expect("clicks") += 1)
        };

        let (mut tree, mut services, env) = setup_tree(&make_view(false), Bounds::xy(100.0, 100.0));
        let mut device = DeviceEventState::default();

        // Press pointer & press Space while focused, then disable before releasing.
        move_mouse(&mut device, &mut tree, [20.0, 20.0], env, &mut services);
        press_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        let space_down = key_event(
            Key::Character(" ".into()),
            ElementState::Pressed(1),
            false,
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &space_down, env, &mut services);

        // Transition disabled: false -> true.
        tree.update(&make_view(true), env, &mut services);
        let _ = input::sync_input_state(&mut tree, env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Default);

        // Releasing both pointer and Space must NOT fire click.
        release_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        let space_up = key_event(
            Key::Character(" ".into()),
            ElementState::Released(0),
            false,
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &space_up, env, &mut services);
        assert_eq!(*clicks.lock().expect("clicks"), 0);
    }

    #[test]
    fn click_area_keyboard_enter_and_space_activation_and_focus_guard() {
        let clicks = Arc::new(Mutex::new(Vec::new()));
        let focus_changes = Arc::new(Mutex::new(Vec::new()));
        let clicks_c = Arc::clone(&clicks);
        let focus_c = Arc::clone(&focus_changes);

        let view = ClickArea::new(Leaf::fixed(100.0, 100.0))
            .on_click(move |ev| clicks_c.lock().expect("clicks").push(ev))
            .on_focus_change(move |fc| focus_c.lock().expect("focus").push(fc));

        let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(100.0, 100.0));

        // Tab to focus the ClickArea.
        let tab = key_event(
            Key::Named(NamedKey::Tab),
            ElementState::Pressed(1),
            false,
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &tab, env, &mut services);
        assert_eq!(
            *focus_changes.lock().expect("focus"),
            vec![FocusChange::new(Presence::Direct, FocusReason::Keyboard)]
        );
        assert!(focus_changes.lock().expect("focus")[0].is_focus_visible());

        // Enter (non-repeat, no cmd mods) fires immediately and stops propagation.
        let enter = key_event(
            Key::Named(NamedKey::Enter),
            ElementState::Pressed(1),
            false,
            Modifiers::empty(),
        );
        let res = input::input(&mut tree, &enter, env, &mut services);
        assert_eq!(res.propagation, Propagation::Stop);
        assert_eq!(
            *clicks.lock().expect("clicks"),
            vec![ClickEvent {
                button: MouseLogicalButton::Primary,
                count: 1,
                position: None,
            }]
        );

        // Repeat Enter stops propagation without firing again; Ctrl+Enter continues without firing.
        let enter_repeat = key_event(
            Key::Named(NamedKey::Enter),
            ElementState::Pressed(1),
            true,
            Modifiers::empty(),
        );
        let res = input::input(&mut tree, &enter_repeat, env, &mut services);
        assert_eq!(res.propagation, Propagation::Stop);
        let ctrl_enter = key_event(
            Key::Named(NamedKey::Enter),
            ElementState::Pressed(1),
            false,
            Modifiers::CONTROL,
        );
        let res = input::input(&mut tree, &ctrl_enter, env, &mut services);
        assert_eq!(res.propagation, Propagation::Continue);
        assert_eq!(clicks.lock().expect("clicks").len(), 1);

        // Space: press stops propagation (without firing), release fires and stops.
        let space_down = key_event(
            Key::Character(" ".into()),
            ElementState::Pressed(1),
            false,
            Modifiers::empty(),
        );
        let res = input::input(&mut tree, &space_down, env, &mut services);
        assert_eq!(res.propagation, Propagation::Stop);
        assert_eq!(clicks.lock().expect("clicks").len(), 1);

        let space_repeat = key_event(
            Key::Character(" ".into()),
            ElementState::Pressed(1),
            true,
            Modifiers::empty(),
        );
        let res = input::input(&mut tree, &space_repeat, env, &mut services);
        assert_eq!(res.propagation, Propagation::Stop);
        assert_eq!(clicks.lock().expect("clicks").len(), 1);

        let space_up = key_event(
            Key::Character(" ".into()),
            ElementState::Released(0),
            false,
            Modifiers::empty(),
        );
        let res = input::input(&mut tree, &space_up, env, &mut services);
        assert_eq!(res.propagation, Propagation::Stop);
        assert_eq!(clicks.lock().expect("clicks").len(), 2);

        // Focus loss while Space is held clears space_pressed so later release does not fire.
        let _ = input::input(&mut tree, &space_down, env, &mut services);
        let _ = input::window_focus_lost(&mut tree, env, &mut services);
        let _ = input::window_focus_gained(&mut tree, env, &mut services);
        let _ = input::input(&mut tree, &space_up, env, &mut services);
        assert_eq!(clicks.lock().expect("clicks").len(), 2);
    }

    #[test]
    fn click_area_does_not_activate_on_keyboard_when_descendant_is_focused() {
        let outer_clicks = Arc::new(Mutex::new(0usize));
        let outer_c = Arc::clone(&outer_clicks);

        let view = ClickArea::new(Leaf {
            measured: Measured::exact(Bounds::xy(100.0, 100.0)),
            focus_policy: FocusPolicy::TabStop,
            hit_policy: HitPolicy::OPAQUE,
        })
        .focus_policy(FocusPolicy::Focusable)
        .on_click(move |_| *outer_c.lock().expect("outer") += 1);

        let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(100.0, 100.0));
        let tab = key_event(
            Key::Named(NamedKey::Tab),
            ElementState::Pressed(1),
            false,
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &tab, env, &mut services);

        let enter = key_event(
            Key::Named(NamedKey::Enter),
            ElementState::Pressed(1),
            false,
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &enter, env, &mut services);
        assert_eq!(*outer_clicks.lock().expect("outer"), 0);
    }

    #[derive(Clone)]
    struct ClickStateVisual {
        state: ClickState,
        tag: u32,
        paints: Arc<Mutex<Vec<(ClickState, u32)>>>,
    }

    impl PartialEq for ClickStateVisual {
        fn eq(&self, other: &Self) -> bool {
            self.state == other.state && self.tag == other.tag
        }
    }

    impl Visual for ClickStateVisual {
        fn paint(
            &self,
            _bounds: Bounds,
            _ctx: &mut Context<'_>,
            _sink: &mut crate::model::PaintSink<'_>,
        ) {
            self.paints
                .lock()
                .expect("paints lock")
                .push((self.state, self.tag));
        }
    }

    #[test]
    fn click_area_visual_state_transitions_and_partial_eq_cache_hit() {
        let paints = Arc::new(Mutex::new(Vec::new()));
        let make_view = |disabled: bool, tag: u32| {
            let paints_c = Arc::clone(&paints);
            PlacedBox {
                offset: [10.0, 10.0],
                child_size: Bounds::xy(60.0, 40.0),
                child: ClickArea::new(Leaf::fixed(60.0, 40.0))
                    .disabled(disabled)
                    .visual(move |state| ClickStateVisual {
                        state,
                        tag,
                        paints: Arc::clone(&paints_c),
                    }),
            }
        };

        let bounds = Bounds::xy(200.0, 200.0);
        let (mut tree, mut services, env) = setup_tree(&make_view(false, 1), bounds);
        let _ = render::render(&mut tree, env, &mut services).expect("initial render");
        assert_eq!(
            *paints.lock().expect("paints"),
            vec![(ClickState::default(), 1)]
        );

        // Fresh closure yielding an equal visual on update -> PartialEq cache hit, no repaint.
        tree.update(&make_view(false, 1), env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("cached render");
        assert_eq!(paints.lock().expect("paints").len(), 1);

        let mut device = DeviceEventState::default();

        // 1. Hover enter.
        move_mouse(&mut device, &mut tree, [25.0, 25.0], env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("hover render");
        assert_eq!(
            paints.lock().expect("paints").last().copied(),
            Some((
                ClickState {
                    hovered: true,
                    ..ClickState::default()
                },
                1,
            ))
        );

        // 2. Pointer press inside -> pressed: true (and pointer focus: focused: true, focus_visible: false).
        press_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        let _ = render::render(&mut tree, env, &mut services).expect("press render");
        let after_press = paints.lock().expect("paints").last().copied().expect("state").0;
        assert!(after_press.pressed);
        assert!(after_press.hovered);
        assert!(after_press.focused);
        assert!(!after_press.focus_visible);

        // 3. Drag outside bounds while pressed -> pressed clears to false.
        move_mouse(&mut device, &mut tree, [150.0, 150.0], env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("drag-out render");
        let after_drag_out = paints.lock().expect("paints").last().copied().expect("state").0;
        assert!(!after_drag_out.pressed);

        // 4. Re-enter bounds while still pressed -> pressed restores to true.
        move_mouse(&mut device, &mut tree, [30.0, 30.0], env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("re-enter render");
        let after_reenter = paints.lock().expect("paints").last().copied().expect("state").0;
        assert!(after_reenter.pressed);

        // 5. CaptureLost while pressed -> pressed clears to false.
        let _ = input::window_focus_lost(&mut tree, env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("capture-lost render");
        let after_lost = paints.lock().expect("paints").last().copied().expect("state").0;
        assert!(!after_lost.pressed);
        let _ = input::window_focus_gained(&mut tree, env, &mut services);
        release_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );

        // Move outside and click empty space to clear hover & pointer focus before testing Tab focus_visible & Space.
        move_mouse(&mut device, &mut tree, [180.0, 180.0], env, &mut services);
        press_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        release_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        let _ = render::render(&mut tree, env, &mut services).expect("unhover and blur render");
        assert_eq!(
            paints.lock().expect("paints").last().copied(),
            Some((ClickState::default(), 1))
        );

        // 6. Keyboard Tab focus -> focused: true, focus_visible: true.
        let tab = key_event(
            Key::Named(NamedKey::Tab),
            ElementState::Pressed(1),
            false,
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &tab, env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("tab focus render");
        assert_eq!(
            paints.lock().expect("paints").last().copied(),
            Some((
                ClickState {
                    focused: true,
                    focus_visible: true,
                    ..ClickState::default()
                },
                1,
            ))
        );

        // 7. Space press sets pressed: true; Space release clears pressed: false.
        let space_down = key_event(
            Key::Character(" ".into()),
            ElementState::Pressed(1),
            false,
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &space_down, env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("space down render");
        assert_eq!(
            paints.lock().expect("paints").last().copied(),
            Some((
                ClickState {
                    pressed: true,
                    focused: true,
                    focus_visible: true,
                    ..ClickState::default()
                },
                1,
            ))
        );

        let space_up = key_event(
            Key::Character(" ".into()),
            ElementState::Released(0),
            false,
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &space_up, env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("space up render");
        assert_eq!(
            paints.lock().expect("paints").last().copied(),
            Some((
                ClickState {
                    focused: true,
                    focus_visible: true,
                    ..ClickState::default()
                },
                1,
            ))
        );

        // 8. Disabled transition clears hover/pressed/focused/focus_visible and sets disabled: true.
        let _ = input::input(&mut tree, &space_down, env, &mut services);
        tree.update(&make_view(true, 1), env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("disabled render");
        assert_eq!(
            paints.lock().expect("paints").last().copied(),
            Some((
                ClickState {
                    disabled: true,
                    ..ClickState::default()
                },
                1,
            ))
        );

        // 9. Changing resolver output on update repaints with new tag.
        tree.update(&make_view(true, 2), env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("updated tag render");
        assert_eq!(
            paints.lock().expect("paints").last().copied(),
            Some((
                ClickState {
                    disabled: true,
                    ..ClickState::default()
                },
                2,
            ))
        );
    }

    #[test]
    fn click_area_rounded_visual_auto_hit_test_and_clip() {
        use crate::model::Color;

        let outer_clicks = Arc::new(Mutex::new(0usize));
        let inner_clicks = Arc::new(Mutex::new(0usize));

        let make_view = |clip: bool| {
            let outer_c = Arc::clone(&outer_clicks);
            let inner_c = Arc::clone(&inner_clicks);
            ClickArea::new(
                ClickArea::new(Leaf::fixed(100.0, 100.0))
                    .on_click(move |_| *inner_c.lock().expect("inner") += 1),
            )
            .visual(|state| {
                let color = if state.pressed {
                    Color::BLACK
                } else {
                    Color::WHITE
                };
                ShapeStyle::circle().fill(color)
            })
            .clip(clip)
            .on_click(move |_| *outer_c.lock().expect("outer") += 1)
        };

        let bounds = Bounds::xy(100.0, 100.0);
        let (mut tree, mut services, env) = setup_tree(&make_view(true), bounds);
        let scene = render::render(&mut tree, env, &mut services).expect("clipped render");
        assert_eq!(scene.phases[0].objects.len(), 1);
        assert_eq!(scene.pixel_masks.len(), 1);

        let mut device = DeviceEventState::default();
        // Corner (2, 2) lies outside the circle visual -> clipped by CLIP_OPAQUE, neither outer nor inner clicks.
        move_mouse(&mut device, &mut tree, [2.0, 2.0], env, &mut services);
        press_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        release_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        assert_eq!(*outer_clicks.lock().expect("outer"), 0);
        assert_eq!(*inner_clicks.lock().expect("inner"), 0);

        // Center (50, 50) lies inside the circle visual -> hits inner child.
        move_mouse(&mut device, &mut tree, [50.0, 50.0], env, &mut services);
        press_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        release_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        assert_eq!(*inner_clicks.lock().expect("inner"), 1);

        // Toggling clip: true -> false marks render dirty and drops pixel masks.
        tree.update(&make_view(false), env, &mut services);
        let unclipped_scene =
            render::render(&mut tree, env, &mut services).expect("unclipped render");
        assert_eq!(unclipped_scene.phases[0].objects.len(), 1);
        assert!(unclipped_scene.pixel_masks.is_empty());

        // Standalone rounded ClickArea without explicit hit_shape uses its resolved visual for hit testing.
        let rounded_clicks = Arc::new(Mutex::new(0usize));
        let rounded_c = Arc::clone(&rounded_clicks);
        let rounded = ClickArea::new(Leaf::fixed(100.0, 100.0))
            .visual(|_| ShapeStyle::rounded(40.0).fill(Color::WHITE))
            .on_click(move |_| *rounded_c.lock().expect("rounded") += 1);
        let (mut rtree, mut rservices, renv) = setup_tree(&rounded, bounds);
        let mut rdev = DeviceEventState::default();
        move_mouse(&mut rdev, &mut rtree, [2.0, 2.0], renv, &mut rservices);
        press_mouse(
            &mut rdev,
            &mut rtree,
            PhysicalMouseButton::Left,
            renv,
            &mut rservices,
        );
        release_mouse(
            &mut rdev,
            &mut rtree,
            PhysicalMouseButton::Left,
            renv,
            &mut rservices,
        );
        assert_eq!(*rounded_clicks.lock().expect("rounded"), 0);

        move_mouse(&mut rdev, &mut rtree, [50.0, 50.0], renv, &mut rservices);
        press_mouse(
            &mut rdev,
            &mut rtree,
            PhysicalMouseButton::Left,
            renv,
            &mut rservices,
        );
        release_mouse(
            &mut rdev,
            &mut rtree,
            PhysicalMouseButton::Left,
            renv,
            &mut rservices,
        );
        assert_eq!(*rounded_clicks.lock().expect("rounded"), 1);
    }

    #[test]
    fn click_area_ignores_press_bubbled_from_unclipped_descendant_outside_hit_shape() {
        let clicks = Arc::new(Mutex::new(0usize));
        let clicks_c = Arc::clone(&clicks);
        let paints = Arc::new(Mutex::new(Vec::new()));
        let paints_c = Arc::clone(&paints);

        // Unclipped ClickArea with circle hit shape wrapping an opaque full-rect child:
        // corner [2, 2] hits the child and bubbles to ClickArea, which must not arm.
        let view = ClickArea::with_hit_shape(
            Leaf {
                measured: Measured::exact(Bounds::xy(100.0, 100.0)),
                focus_policy: FocusPolicy::None,
                hit_policy: HitPolicy::OPAQUE,
            },
            ShapeStyle::circle(),
        )
        .visual(move |state| ClickStateVisual {
            state,
            tag: 1,
            paints: Arc::clone(&paints_c),
        })
        .on_click(move |_| *clicks_c.lock().expect("clicks") += 1);

        let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(100.0, 100.0));
        let mut device = DeviceEventState::default();

        // Press at corner [2, 2] outside circle, then drag inside to [50, 50] and release:
        // because press was outside hit_shape, ClickArea never armed and must not fire on_click.
        move_mouse(&mut device, &mut tree, [2.0, 2.0], env, &mut services);
        let press_ev = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Pressed(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("press event");
        let eff = input::input(&mut tree, &press_ev, env, &mut services);
        assert_eq!(eff.propagation, Propagation::Continue);
        let _ = render::render(&mut tree, env, &mut services).expect("render");
        assert!(
            !paints
                .lock()
                .expect("paints")
                .last()
                .expect("state")
                .0
                .pressed
        );

        move_mouse(&mut device, &mut tree, [50.0, 50.0], env, &mut services);
        release_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        assert_eq!(*clicks.lock().expect("clicks"), 0);

        // Pressing inside circle [50, 50], moving outside [2, 2], then back inside [50, 50]
        // and releasing still works with shared capture.
        press_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        move_mouse(&mut device, &mut tree, [2.0, 2.0], env, &mut services);
        move_mouse(&mut device, &mut tree, [50.0, 50.0], env, &mut services);
        release_mouse(
            &mut device,
            &mut tree,
            PhysicalMouseButton::Left,
            env,
            &mut services,
        );
        assert_eq!(*clicks.lock().expect("clicks"), 1);
    }

    #[test]
    fn click_area_enter_repeat_does_not_leak_to_ancestor_key_area() {
        use crate::function::KeyArea;

        let clicks = Arc::new(Mutex::new(0usize));
        let ancestor_enters = Arc::new(Mutex::new(0usize));
        let clicks_c = Arc::clone(&clicks);
        let ancestor_c = Arc::clone(&ancestor_enters);

        let view = KeyArea::new(
            ClickArea::new(Leaf::fixed(100.0, 100.0))
                .on_click(move |_| *clicks_c.lock().expect("clicks") += 1),
        )
        .on_key_down(move |k| {
            if matches!(k.logical_key(), Key::Named(NamedKey::Enter)) {
                *ancestor_c.lock().expect("ancestor") += 1;
            }
            Propagation::Continue
        });

        let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(100.0, 100.0));
        let tab = key_event(
            Key::Named(NamedKey::Tab),
            ElementState::Pressed(1),
            false,
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &tab, env, &mut services);

        let enter_initial = key_event(
            Key::Named(NamedKey::Enter),
            ElementState::Pressed(1),
            false,
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &enter_initial, env, &mut services);

        let enter_repeat = key_event(
            Key::Named(NamedKey::Enter),
            ElementState::Pressed(1),
            true,
            Modifiers::empty(),
        );
        let res = input::input(&mut tree, &enter_repeat, env, &mut services);
        assert_eq!(res.propagation, Propagation::Stop);
        assert_eq!(*clicks.lock().expect("clicks"), 1);
        assert_eq!(*ancestor_enters.lock().expect("ancestor"), 0);
    }
}
