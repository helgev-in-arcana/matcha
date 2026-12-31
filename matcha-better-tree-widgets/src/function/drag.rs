//! Pointer drag gesture recognizer ([`DragArea`], [`DragState`], and [`DragEvent`]).
//!
//! `DragArea` is a single-child wrapper (headless by default, or optionally decorated with
//! a state-driven [`DragArea::visual`] and [`DragArea::clip`]) with a two-stage capture
//! state machine (`Idle -> Pending -> Dragging`). When `threshold > 0.0`, initial press
//! acquires [`PointerCapture::Shared`] and continues propagation so an enclosing
//! [`super::ClickArea`] can handle ordinary clicks; once pointer movement reaches `threshold`,
//! `DragArea` upgrades to [`PointerCapture::Exclusive`] and stops propagation, causing the
//! framework to cancel competing shared-capture holders via [`WidgetEvent::CaptureLost`].
//!
//! Drag deltas are derived from the framework-transformed [`DeviceEvent::drag_start_ray`]
//! paired with [`DeviceEvent::mouse_position`], which keeps deltas HiDPI-accurate and free
//! of feedback oscillation even when the widget translates itself during a drag.

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Extent};
use matcha_better_tree::widget::{
    CursorIcon, DeviceEvent, Dirty, Draw, HitPolicy, InputEffect, InputPolicy, MouseRay,
    PointerCapture, TreeContext, View, Widget, WidgetEvent, WidgetInput, WidgetRender,
    apply_widget,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, MouseInput, MouseLogicalButton,
};

use crate::metrics::sanitize_non_negative;
use crate::model::{EmptyVisual, ShapeStyle, Visual};

use super::SharedCallback;
use super::visual_slot::{VisualResolver, VisualSlot};

/// Interaction state passed to a [`DragArea::visual`] resolver.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct DragState {
    /// `true` while the pointer is hovering over this `DragArea` or any descendant.
    pub hovered: bool,
    /// `true` after pointer press while waiting for movement to reach the drag threshold.
    pub pending: bool,
    /// `true` while an active drag gesture is in progress.
    pub dragging: bool,
    /// `true` while this `DragArea` is disabled.
    pub disabled: bool,
}

/// Payload emitted by [`DragArea`] on drag start, move, end, and cancel transitions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DragEvent {
    /// Logical mouse button driving this drag gesture.
    pub button: MouseLogicalButton,
    /// Local ray and shape intersection sampled at press time.
    pub start_ray: MouseRay,
    pub start_position_3d: [f32; 3],
    /// Current local ray (last valid sample on cancellation).
    pub ray: MouseRay,
    /// Current hit on the shape. Capture can continue outside it.
    pub position_3d: Option<[f32; 3]>,
    /// Drag origin on the local XY plane. If the press ray misses that plane,
    /// all 2D positions and deltas use DeviceEvent::mouse_viewport_position
    /// in the host's original screen units (physical pixels on native windows).
    pub start_position: [f32; 2],
    /// Current pointer position in the same coordinates as the drag origin.
    /// Holds the last position if the XY plane turns edge-on during a local drag.
    pub position: [f32; 2],
    /// Incremental displacement since the previous drag event.
    pub delta: [f32; 2],
    /// Cumulative displacement from the drag origin.
    pub total_delta: [f32; 2],
}

/// Single-child wrapper that recognizes pointer drag gestures with an optional distance
/// threshold, two-stage (`Shared` -> `Exclusive`) pointer capture, and optional state-driven
/// visuals.
///
/// When pairing with [`super::ClickArea`] on the same element, place `DragArea` inside
/// `ClickArea` (e.g. `view.drag_area().threshold(...).click_area()`) so `DragArea` receives
/// pointer movement first and can upgrade to exclusive capture once the threshold is reached.
#[derive(Clone)]
pub struct DragArea<V: View, M: Visual = ShapeStyle, R: Visual = EmptyVisual> {
    child: V,
    hit_shape: Option<M>,
    visual: Option<VisualResolver<DragState, R>>,
    clip: bool,
    button: MouseLogicalButton,
    threshold: f32,
    disabled: bool,
    cursor: Option<CursorIcon>,
    dragging_cursor: Option<CursorIcon>,
    on_drag_start: Option<SharedCallback<DragEvent>>,
    on_drag_move: Option<SharedCallback<DragEvent>>,
    on_drag_end: Option<SharedCallback<DragEvent>>,
    on_drag_cancel: Option<SharedCallback<DragEvent>>,
    key: Option<u64>,
    label: Option<String>,
}

impl<V: View> DragArea<V, ShapeStyle, EmptyVisual> {
    /// Creates a `DragArea` with a default rectangular hit shape covering its layout bounds
    /// (or the resolved [`Self::visual`] shape when one is attached).
    ///
    /// Defaults to [`MouseLogicalButton::Primary`], `threshold = 0.0`, enabled
    /// (`disabled = false`), and no cursor override.
    #[must_use]
    pub fn new(child: V) -> Self {
        Self::from_child(child, None)
    }
}

impl<V: View, M: Visual> DragArea<V, M, EmptyVisual> {
    /// Creates a `DragArea` whose pointer hit region is explicitly defined by `hit_shape`.
    #[must_use]
    pub fn with_hit_shape(child: V, hit_shape: M) -> Self {
        Self::from_child(child, Some(hit_shape))
    }

    fn from_child(child: V, hit_shape: Option<M>) -> Self {
        Self {
            child,
            hit_shape,
            visual: None,
            clip: false,
            button: MouseLogicalButton::Primary,
            threshold: 0.0,
            disabled: false,
            cursor: None,
            dragging_cursor: None,
            on_drag_start: None,
            on_drag_move: None,
            on_drag_end: None,
            on_drag_cancel: None,
            key: None,
            label: None,
        }
    }
}

impl<V: View, M: Visual, R: Visual> DragArea<V, M, R> {
    /// Attaches a state-driven [`Visual`] resolver painted behind the child.
    ///
    /// When no explicit hit shape was set via [`DragArea::with_hit_shape`], the resolved
    /// visual also defines the pointer hit-test shape and optional clip mask.
    #[must_use]
    pub fn visual<R2: Visual>(
        self,
        resolver: impl Fn(DragState) -> R2 + utils::MaybeSendSync + 'static,
    ) -> DragArea<V, M, R2> {
        DragArea {
            child: self.child,
            hit_shape: self.hit_shape,
            visual: Some(Arc::new(resolver)),
            clip: self.clip,
            button: self.button,
            threshold: self.threshold,
            disabled: self.disabled,
            cursor: self.cursor,
            dragging_cursor: self.dragging_cursor,
            on_drag_start: self.on_drag_start,
            on_drag_move: self.on_drag_move,
            on_drag_end: self.on_drag_end,
            on_drag_cancel: self.on_drag_cancel,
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

    /// Selects which logical mouse button initiates a drag.
    #[must_use]
    pub fn button(mut self, button: MouseLogicalButton) -> Self {
        self.button = button;
        self
    }

    /// Sets the minimum pointer movement distance before a press upgrades into an active drag.
    ///
    /// Uses the same units as [`DragEvent::delta`]. Negative or non-finite values are sanitized to `0.0`.
    #[must_use]
    pub fn threshold(mut self, threshold: f32) -> Self {
        self.threshold = sanitize_non_negative(threshold);
        self
    }

    /// Disables drag recognition and cursor overrides. Transitioning from enabled to disabled
    /// during an active drag cancels the drag and invokes `on_drag_cancel`.
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    /// Sets the declarative cursor icon shown when hovered while idle or pending.
    #[must_use]
    pub fn cursor(mut self, cursor: Option<CursorIcon>) -> Self {
        self.cursor = cursor;
        self
    }

    /// Sets the declarative cursor icon shown while a drag is active (falls back to `cursor`).
    #[must_use]
    pub fn dragging_cursor(mut self, dragging_cursor: Option<CursorIcon>) -> Self {
        self.dragging_cursor = dragging_cursor;
        self
    }

    /// Registers a handler invoked when a drag enters the active dragging state.
    #[must_use]
    pub fn on_drag_start(
        mut self,
        handler: impl Fn(DragEvent) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_drag_start = Some(Arc::new(handler));
        self
    }

    /// Registers a handler invoked on each pointer move during an active drag.
    #[must_use]
    pub fn on_drag_move(
        mut self,
        handler: impl Fn(DragEvent) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_drag_move = Some(Arc::new(handler));
        self
    }

    /// Registers a handler invoked when the drag completes on target button release.
    #[must_use]
    pub fn on_drag_end(
        mut self,
        handler: impl Fn(DragEvent) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_drag_end = Some(Arc::new(handler));
        self
    }

    /// Registers a handler invoked when an active drag is cancelled by capture loss
    /// or by becoming disabled.
    #[must_use]
    pub fn on_drag_cancel(
        mut self,
        handler: impl Fn(DragEvent) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_drag_cancel = Some(Arc::new(handler));
        self
    }

    view_builders!(key, label);
}

impl<V: View + fmt::Debug, M: Visual + fmt::Debug, R: Visual> fmt::Debug for DragArea<V, M, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DragArea")
            .field("child", &self.child)
            .field("hit_shape", &self.hit_shape)
            .field("has_visual", &self.visual.is_some())
            .field("clip", &self.clip)
            .field("button", &self.button)
            .field("threshold", &self.threshold)
            .field("disabled", &self.disabled)
            .field("cursor", &self.cursor)
            .field("dragging_cursor", &self.dragging_cursor)
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl<V: View, M: Visual, R: Visual> View for DragArea<V, M, R> {
    type W = DragAreaWidget<V, M, R>;
    type ChildData = ();

    view_metadata!();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let result = apply_widget(
            widget,
            || {
                let initial_state = DragState {
                    disabled: self.disabled,
                    ..DragState::default()
                };
                DragAreaWidget::<V, M, R> {
                    hit_shape: self.hit_shape.clone(),
                    visual: VisualSlot::build(self.visual.clone(), initial_state),
                    clip: self.clip,
                    button: self.button,
                    threshold: self.threshold,
                    disabled: self.disabled,
                    cursor: self.cursor,
                    dragging_cursor: self.dragging_cursor,
                    on_drag_start: self.on_drag_start.clone(),
                    on_drag_move: self.on_drag_move.clone(),
                    on_drag_end: self.on_drag_end.clone(),
                    on_drag_cancel: self.on_drag_cancel.clone(),
                    hovered: false,
                    phase: DragPhase::Idle,
                    _marker: PhantomData,
                }
            },
            |widget| widget.update(self),
        );
        ctx.children(|children| children.child(&self.child));
        result
    }
}

#[derive(Debug, Clone, Copy)]
struct DragSession {
    last: DragEvent,
    last_viewport_pos: [f32; 2],
}

#[derive(Debug, Clone, Copy, Default)]
enum DragPhase {
    #[default]
    Idle,
    Pending(DragSession),
    Dragging(DragSession),
}

pub struct DragAreaWidget<V: View, M: Visual, R: Visual> {
    hit_shape: Option<M>,
    visual: VisualSlot<DragState, R>,
    clip: bool,
    button: MouseLogicalButton,
    threshold: f32,
    disabled: bool,
    cursor: Option<CursorIcon>,
    dragging_cursor: Option<CursorIcon>,
    on_drag_start: Option<SharedCallback<DragEvent>>,
    on_drag_move: Option<SharedCallback<DragEvent>>,
    on_drag_end: Option<SharedCallback<DragEvent>>,
    on_drag_cancel: Option<SharedCallback<DragEvent>>,
    hovered: bool,
    phase: DragPhase,
    _marker: PhantomData<fn() -> V>,
}

fn drag_origin_for_button(event: &DeviceEvent, button: MouseLogicalButton) -> Option<[f32; 2]> {
    if let Some((ray, drag_button)) = event.drag_start_ray()
        && drag_button == button
    {
        return ray.intersect_xy();
    }
    if let DeviceEventData::MouseInput {
        dragging_from_primary,
        dragging_from_secondary,
        dragging_from_middle,
        ..
    } = event.event()
    {
        let origin = match button {
            MouseLogicalButton::Primary => *dragging_from_primary,
            MouseLogicalButton::Secondary => *dragging_from_secondary,
            MouseLogicalButton::Middle => *dragging_from_middle,
            MouseLogicalButton::Back | MouseLogicalButton::Forward => None,
        }?;
        return (origin[0].is_finite() && origin[1].is_finite()).then_some(origin);
    }
    None
}

impl DragSession {
    fn advance(
        &mut self,
        event: &DeviceEvent,
        hit_test: impl FnOnce(MouseRay) -> Option<f32>,
    ) -> Option<DragEvent> {
        let ray = event.mouse_ray()?;
        let viewport = event.mouse_viewport_position();
        let last = self.last;
        let position_3d = hit_test(ray).map(|t| ray.point_at(t).into());
        // Keep the coordinate system fixed for the lifetime of the gesture.
        let (position, origin) = if last.start_ray.intersect_xy().is_some() {
            let Some(pos) = ray.intersect_xy() else {
                self.last = DragEvent {
                    ray,
                    position_3d,
                    ..self.stationary()
                };
                return Some(self.last);
            };
            (pos, drag_origin_for_button(event, last.button))
        } else {
            (viewport, Some(last.start_position))
        };
        // Release can clear the drag ray. Preserve accumulated movement when
        // only the widget moved, as on a drag that translates its own widget.
        let (start_position, total_delta) =
            if origin.is_none() && viewport == self.last_viewport_pos {
                (
                    std::array::from_fn(|i| position[i] - last.total_delta[i]),
                    last.total_delta,
                )
            } else {
                let start = origin.unwrap_or(last.start_position);
                (start, std::array::from_fn(|i| position[i] - start[i]))
            };
        self.last_viewport_pos = viewport;
        self.last = DragEvent {
            ray,
            position_3d,
            start_position,
            position,
            total_delta,
            delta: std::array::from_fn(|i| total_delta[i] - last.total_delta[i]),
            ..last
        };
        Some(self.last)
    }

    fn stationary(self) -> DragEvent {
        DragEvent {
            delta: [0.0; 2],
            ..self.last
        }
    }
}

impl<V: View, M: Visual, R: Visual> DragAreaWidget<V, M, R> {
    fn current_state(&self) -> DragState {
        if self.disabled {
            return DragState {
                hovered: false,
                pending: false,
                dragging: false,
                disabled: true,
            };
        }
        DragState {
            hovered: self.hovered,
            pending: matches!(self.phase, DragPhase::Pending(_)),
            dragging: matches!(self.phase, DragPhase::Dragging(_)),
            disabled: false,
        }
    }

    fn cancel_active_drag(&mut self) {
        let previous = std::mem::replace(&mut self.phase, DragPhase::Idle);
        if let DragPhase::Dragging(session) = previous
            && let Some(cb) = &self.on_drag_cancel
        {
            cb(session.stationary());
        }
    }

    fn handle_press(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context<'_>,
    ) -> InputEffect {
        if self.disabled {
            return InputEffect::default();
        }
        match self.phase {
            DragPhase::Dragging(_) => {
                return InputEffect::stop(Dirty::empty(), PointerCapture::Exclusive);
            }
            DragPhase::Pending(_) => {
                return InputEffect::propagate(Dirty::empty(), PointerCapture::Shared);
            }
            DragPhase::Idle => {}
        }

        let Some(ray) = event.mouse_ray() else {
            return InputEffect::default();
        };
        let Some(t) = self.hit_test(bounds, ray, ctx) else {
            return InputEffect::default();
        };
        let viewport = event.mouse_viewport_position();
        let pos = ray.intersect_xy().unwrap_or(viewport);
        let point = ray.point_at(t).into();
        let session = DragSession {
            last: DragEvent {
                button: self.button,
                start_ray: ray,
                start_position_3d: point,
                ray,
                position_3d: Some(point),
                start_position: pos,
                position: pos,
                delta: [0.0; 2],
                total_delta: [0.0; 2],
            },
            last_viewport_pos: viewport,
        };

        if self.threshold <= 0.0 {
            self.phase = DragPhase::Dragging(session);
            let dirty = self.visual.sync_state(self.current_state());
            if let Some(cb) = &self.on_drag_start {
                cb(session.last);
            }
            InputEffect::stop(dirty, PointerCapture::Exclusive)
        } else {
            self.phase = DragPhase::Pending(session);
            let dirty = self.visual.sync_state(self.current_state());
            InputEffect::propagate(dirty, PointerCapture::Shared)
        }
    }

    fn handle_release(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context,
    ) -> InputEffect {
        match std::mem::replace(&mut self.phase, DragPhase::Idle) {
            DragPhase::Idle => InputEffect::default(),
            DragPhase::Pending(_) => {
                let dirty = self.visual.sync_state(self.current_state());
                InputEffect::propagate(dirty, PointerCapture::None)
            }
            DragPhase::Dragging(mut session) => {
                let drag_event = session
                    .advance(event, |ray| self.hit_test(bounds, ray, ctx))
                    .unwrap_or_else(|| session.stationary());
                let dirty = self.visual.sync_state(self.current_state());
                if let Some(cb) = &self.on_drag_end {
                    cb(drag_event);
                }
                InputEffect::stop(dirty, PointerCapture::None)
            }
        }
    }

    fn handle_other_mouse(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        mouse_event: Option<MouseInput>,
        ctx: &mut Context,
    ) -> InputEffect {
        let is_move = matches!(mouse_event, None | Some(MouseInput::Moved { .. }));
        match self.phase {
            DragPhase::Idle => InputEffect::default(),
            DragPhase::Pending(mut session) => {
                let press = session.last;
                if is_move
                    && let Some(step) =
                        session.advance(event, |ray| self.hit_test(bounds, ray, ctx))
                    && step.total_delta[0].hypot(step.total_delta[1]) >= self.threshold
                {
                    self.phase = DragPhase::Dragging(session);
                    let dirty = self.visual.sync_state(self.current_state());
                    if let Some(cb) = &self.on_drag_start {
                        cb(DragEvent {
                            start_position: step.start_position,
                            position: step.start_position,
                            ..press
                        });
                    }
                    if step.total_delta != [0.0; 2]
                        && let Some(cb) = &self.on_drag_move
                    {
                        cb(step);
                    }
                    return InputEffect::stop(dirty, PointerCapture::Exclusive);
                }
                InputEffect::propagate(Dirty::empty(), PointerCapture::Shared)
            }
            DragPhase::Dragging(mut session) => {
                if is_move
                    && let Some(step) =
                        session.advance(event, |ray| self.hit_test(bounds, ray, ctx))
                {
                    self.phase = DragPhase::Dragging(session);
                    if let Some(cb) = &self.on_drag_move {
                        cb(step);
                    }
                }
                InputEffect::stop(Dirty::empty(), PointerCapture::Exclusive)
            }
        }
    }
}

impl<V: View, M: Visual, R: Visual> DragAreaWidget<V, M, R> {
    fn update(&mut self, view: &DragArea<V, M, R>) -> Dirty {
        let clip_changed =
            self.clip != view.clip || (view.clip && self.hit_shape != view.hit_shape);
        let becoming_disabled = !self.disabled && view.disabled;
        let button_changed = self.button != view.button;

        if becoming_disabled || button_changed {
            self.cancel_active_drag();
        }

        let hit_changed = self.hit_shape != view.hit_shape;
        self.hit_shape = view.hit_shape.clone();
        self.clip = view.clip;
        self.button = view.button;
        self.threshold = view.threshold;
        self.disabled = view.disabled;
        self.cursor = view.cursor;
        self.dragging_cursor = view.dragging_cursor;
        self.on_drag_start = view.on_drag_start.clone();
        self.on_drag_move = view.on_drag_move.clone();
        self.on_drag_end = view.on_drag_end.clone();
        self.on_drag_cancel = view.on_drag_cancel.clone();

        let mut visual_dirty = self
            .visual
            .sync_resolver(view.visual.clone(), self.current_state());
        if hit_changed {
            visual_dirty |= Dirty::BOUNDS;
        }
        if clip_changed {
            visual_dirty | Dirty::RENDER
        } else {
            visual_dirty
        }
    }
}

impl<V: View, M: Visual, R: Visual> Widget for DragAreaWidget<V, M, R> {
    type V = DragArea<V, M, R>;
}

impl<V: View, M: Visual, R: Visual> WidgetInput for DragAreaWidget<V, M, R> {
    fn hit_bounds(&self, bounds: Bounds) -> Extent {
        self.visual.hit_bounds(self.hit_shape.as_ref(), bounds)
    }

    fn input(&mut self, bounds: Bounds, event: &DeviceEvent, ctx: &mut Context<'_>) -> InputEffect {
        let DeviceEventData::MouseInput {
            event: mouse_event, ..
        } = event.event()
        else {
            return InputEffect::default();
        };

        if matches!(
            mouse_event,
            Some(MouseInput::Scroll { .. } | MouseInput::ScrollRaw { .. })
        ) {
            return InputEffect::default();
        }

        match *mouse_event {
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(_),
                button,
            }) if button == self.button => self.handle_press(bounds, event, ctx),
            Some(MouseInput::Click {
                click_state: ElementState::Released(_),
                button,
            }) if button == self.button => self.handle_release(bounds, event, ctx),
            other => self.handle_other_mouse(bounds, event, other, ctx),
        }
    }

    fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
        match event {
            WidgetEvent::AppLifecycle(_) => Dirty::empty(),
            WidgetEvent::HoverChanged(presence) => {
                self.hovered = presence.is_within();
                self.visual.sync_state(self.current_state())
            }
            WidgetEvent::CaptureLost => {
                self.cancel_active_drag();
                self.visual.sync_state(self.current_state())
            }
            WidgetEvent::PressedChanged(_) | WidgetEvent::FocusChanged { .. } => Dirty::empty(),
        }
    }

    fn input_policy(&self) -> InputPolicy {
        InputPolicy {
            hit: if self.clip {
                HitPolicy::CLIP_OPAQUE
            } else {
                HitPolicy::OPAQUE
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
        if self.disabled {
            None
        } else if matches!(self.phase, DragPhase::Dragging(_)) {
            self.dragging_cursor.or(self.cursor)
        } else {
            self.cursor
        }
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> Option<f32> {
        self.visual
            .hit_test_with(self.hit_shape.as_ref(), bounds, ray, ctx)
    }
}

impl<V: View, M: Visual, R: Visual> WidgetRender for DragAreaWidget<V, M, R> {
    fn paint_bounds(&self, bounds: Bounds) -> Extent {
        self.visual.paint_bounds(bounds)
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        self.visual
            .render_with(self.hit_shape.as_ref(), self.clip, bounds, ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{move_mouse, pointer_ray, setup_ui};
    use matcha_better_tree::metrics::{Constraints, Measured, Position};
    use matcha_better_tree::widget::{Children, LayoutEffect, MeasureChildren, Propagation};
    use nalgebra::Matrix4;
    use std::sync::{Arc, Mutex};

    use matcha_better_tree::StandaloneUi;
    use matcha_better_tree::env::FrameEnv;
    use matcha_window::event::device_event::DeviceEventState;
    use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
    use nalgebra::Vector3;

    #[derive(Clone)]
    struct Leaf {
        measured: Measured,
        hit_policy: HitPolicy,
    }

    impl Leaf {
        fn fixed(w: f32, h: f32) -> Self {
            Self {
                measured: Measured::exact(Bounds::xy(w, h)),
                hit_policy: HitPolicy::PASSTHROUGH,
            }
        }
    }

    impl View for Leaf {
        type W = Self;
        type ChildData = ();

        fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
            if let Some(mut widget) = widget {
                widget.measured = self.measured;
                widget.hit_policy = self.hit_policy;
                (widget, Dirty::empty())
            } else {
                (Box::new(self.clone()), Dirty::empty())
            }
        }
    }

    impl Widget for Leaf {
        type V = Self;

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
    }

    impl WidgetInput for Leaf {
        fn input_policy(&self) -> InputPolicy {
            InputPolicy {
                hit: self.hit_policy,
                ..Default::default()
            }
        }
    }

    impl WidgetRender for Leaf {}

    struct MovableBox<V: View> {
        offset: [f32; 2],
        child_size: Bounds,
        observed: Arc<Mutex<Option<Measured>>>,
        child: V,
    }

    impl<V: View> View for MovableBox<V> {
        type W = MovableBoxWidget<V>;
        type ChildData = ();

        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            ctx: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            let (widget, dirty) = if let Some(mut widget) = widget {
                let dirty = if widget.offset != self.offset || widget.child_size != self.child_size
                {
                    widget.offset = self.offset;
                    widget.child_size = self.child_size;
                    Dirty::LAYOUT
                } else {
                    Dirty::empty()
                };
                (widget, dirty)
            } else {
                (
                    Box::new(MovableBoxWidget::<V> {
                        offset: self.offset,
                        child_size: self.child_size,
                        observed: Arc::clone(&self.observed),
                        _marker: PhantomData,
                    }),
                    Dirty::empty(),
                )
            };
            ctx.children(|children| children.child(&self.child));
            (widget, dirty)
        }
    }

    struct MovableBoxWidget<V: View> {
        offset: [f32; 2],
        child_size: Bounds,
        observed: Arc<Mutex<Option<Measured>>>,
        _marker: PhantomData<fn() -> V>,
    }

    impl<V: View> Widget for MovableBoxWidget<V> {
        type V = MovableBox<V>;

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
            *self.observed.lock().expect("observed") = Some(out);
            out
        }

        fn layout(
            &mut self,
            _bounds: Bounds,
            mut children: Children<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            children.for_each(|_, mut child| {
                let m = child.measure(Constraints::from_max_bounds(self.child_size), ctx);
                *self.observed.lock().expect("observed") = Some(m);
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
    }

    impl<V: View> WidgetInput for MovableBoxWidget<V> {}

    impl<V: View> WidgetRender for MovableBoxWidget<V> {}

    fn press_mouse(
        device: &mut DeviceEventState,
        ui: &mut StandaloneUi,
        button: PhysicalMouseButton,
        env: FrameEnv,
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
            .expect("press");
        let _ = ui.input(&ev, env);
    }

    fn release_mouse(
        device: &mut DeviceEventState,
        ui: &mut StandaloneUi,
        button: PhysicalMouseButton,
        env: FrameEnv,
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
            .expect("release");
        let _ = ui.input(&ev, env);
    }

    fn assert_vec2_approx(actual: [f32; 2], expected: [f32; 2]) {
        assert!(
            (actual[0] - expected[0]).abs() < 1e-4 && (actual[1] - expected[1]).abs() < 1e-4,
            "expected {expected:?}, got {actual:?}"
        );
    }

    #[test]
    fn side_face_click_and_drag_retain_depth_without_an_xy_intersection() {
        #[derive(Clone, PartialEq)]
        struct Side;
        impl Visual for Side {
            fn paint(&self, _: Bounds, _: &mut Context, _: &mut crate::model::PaintSink) {}
            fn hit_test(&self, _: Bounds, ray: MouseRay, _: &mut Context) -> Option<f32> {
                let t = -ray.origin.x / ray.direction.x;
                (t.is_finite() && t >= 0. && ray.point_at(t).z <= 40.).then_some(t)
            }
        }
        let bounds = Bounds::new(100., 100., 40.);
        let (send, clicks) = std::sync::mpsc::channel();
        let click = crate::function::ClickArea::with_hit_shape(Leaf::fixed(100., 100.), Side)
            .on_click(move |ev| send.send(ev).unwrap());
        let (mut ui, env) = setup_ui(&click, bounds);
        let mut device = DeviceEventState::default();
        // Local X is screen depth, local Z is screen X.
        let transform = Matrix4::new(
            0., 0., 1., -4., 0., 1., 0., 0., 1., 0., 0., 0., 0., 0., 0., 1.,
        );
        let mut input = |ui: &mut StandaloneUi, event| {
            let raw = DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(event),
            });
            let _ = ui.input(
                &device.process(raw).unwrap().to_local(Some(&transform)),
                env,
            );
        };
        let button = |state| MouseInput::ButtonInput {
            state,
            button: PhysicalMouseButton::Left,
        };
        input(
            &mut ui,
            MouseInput::Moved {
                position: [12., 8.],
            },
        );
        input(&mut ui, button(ElementState::Pressed(0)));
        input(&mut ui, button(ElementState::Released(0)));
        let clicked = clicks.try_recv().unwrap();
        assert_eq!(clicked.position, None);
        assert_eq!(clicked.position_3d, Some([0., 8., 12.]));
        assert_eq!(clicked.ray.unwrap().direction, Vector3::x());

        let (send, moves) = std::sync::mpsc::channel();
        let drag = DragArea::with_hit_shape(Leaf::fixed(100., 100.), Side)
            .threshold(2.)
            .on_drag_move(move |ev| send.send(ev).unwrap());
        let (mut ui, _) = setup_ui(&drag, bounds);
        input(&mut ui, button(ElementState::Pressed(0)));
        input(
            &mut ui,
            MouseInput::Moved {
                position: [24., 9.],
            },
        );
        let step = moves.try_recv().unwrap();
        assert_eq!(step.start_position_3d, [0., 8., 12.]);
        assert_eq!(step.position_3d, Some([0., 9., 24.]));
        assert_eq!(step.delta, [12., 1.]);
        input(
            &mut ui,
            MouseInput::Moved {
                position: [50., 10.],
            },
        );
        let outside = moves.try_recv().unwrap();
        assert_eq!(outside.position_3d, None);
        assert_eq!(outside.ray.origin.z, 50.);

        // A drag that started on the XY plane still delivers the current ray
        // if that plane rotates edge-on during capture.
        let (send, moves) = std::sync::mpsc::channel();
        let drag =
            DragArea::new(Leaf::fixed(100., 100.)).on_drag_move(move |ev| send.send(ev).unwrap());
        let (mut ui, _) = setup_ui(&drag, bounds);
        let mut front = DeviceEventState::default();
        move_mouse(&mut front, &mut ui, [10., 8.], env);
        press_mouse(&mut front, &mut ui, PhysicalMouseButton::Left, env);
        input(
            &mut ui,
            MouseInput::Moved {
                position: [30., 9.],
            },
        );
        let edge = moves.try_recv().unwrap();
        assert_eq!(edge.ray.direction, Vector3::x());
        assert_eq!(edge.position_3d, None);
        assert_eq!(edge.position, [10., 8.]);
        assert_eq!(edge.delta, [0.; 2]);

        // A trigonometric quarter-turn leaves a tiny nonzero direction.z.
        // The distant XY intersection must not turn one pixel into a huge drag.
        let turn = Matrix4::from_axis_angle(&Vector3::y_axis(), -std::f32::consts::FRAC_PI_2);
        let (send, moves) = std::sync::mpsc::channel();
        let drag = DragArea::with_hit_shape(Leaf::fixed(100., 100.), Side)
            .on_drag_move(move |ev| send.send(ev).unwrap());
        let (mut ui, _) = setup_ui(&drag, bounds);
        let mut state = DeviceEventState::default();
        for event in [
            MouseInput::Moved {
                position: [12., 8.],
            },
            button(ElementState::Pressed(0)),
            MouseInput::Moved {
                position: [13., 8.],
            },
        ] {
            let raw = DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(event),
            });
            let _ = ui.input(&state.process(raw).unwrap().to_local(Some(&turn)), env);
        }
        let step = moves.try_recv().unwrap();
        assert_eq!(step.start_position, [12., 8.]);
        assert_eq!(step.delta, [1., 0.]);
    }

    #[test]
    fn drag_area_immediate_lifecycle_cursors_headless_and_measured_z() {
        let starts = Arc::new(Mutex::new(Vec::new()));
        let moves = Arc::new(Mutex::new(Vec::new()));
        let ends = Arc::new(Mutex::new(Vec::new()));
        let observed = Arc::new(Mutex::new(None));

        let child_m = Measured::new(
            Bounds::new(10.0, 10.0, 1.0),
            Bounds::new(60.0, 40.0, 2.0),
            Bounds::new(120.0, 80.0, 3.0),
        );
        let starts_c = Arc::clone(&starts);
        let moves_c = Arc::clone(&moves);
        let ends_c = Arc::clone(&ends);

        let drag = DragArea::new(Leaf {
            measured: child_m,
            hit_policy: HitPolicy::PASSTHROUGH,
        })
            .cursor(Some(CursorIcon::Grab))
            .dragging_cursor(Some(CursorIcon::Grabbing))
            .on_drag_start(move |ev| starts_c.lock().expect("starts").push(ev))
            .on_drag_move(move |ev| moves_c.lock().expect("moves").push(ev))
            .on_drag_end(move |ev| ends_c.lock().expect("ends").push(ev))
            .key(3)
            .label("slider-thumb");

        assert_eq!(View::key(&drag), Some(3));
        assert_eq!(View::label(&drag), Some("slider-thumb"));

        let root = MovableBox {
            offset: [10.0, 20.0],
            child_size: Bounds::new(60.0, 40.0, 2.0),
            observed: Arc::clone(&observed),
            child: drag,
        };
        let (mut ui, env) = setup_ui(&root, Bounds::new(200.0, 200.0, 5.0));

        assert_eq!(*observed.lock().expect("observed"), Some(child_m));
        let scene = ui.render(env).expect("render");
        assert!(scene.phases[0].objects.is_empty());

        let mut device = DeviceEventState::default();
        move_mouse(&mut device, &mut ui, [25.0, 35.0], env);
        assert_eq!(ui.cursor_icon(), CursorIcon::Grab);

        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        assert_eq!(ui.cursor_icon(), CursorIcon::Grabbing);
        assert_eq!(
            *starts.lock().expect("starts"),
            vec![DragEvent {
                button: MouseLogicalButton::Primary,
                start_position: [15.0, 15.0],
                position: [15.0, 15.0],
                start_ray: pointer_ray([15.0, 15.0]),
                start_position_3d: [15.0, 15.0, 0.0],
                ray: pointer_ray([15.0, 15.0]),
                position_3d: Some([15.0, 15.0, 0.0]),
                delta: [0.0, 0.0],
                total_delta: [0.0, 0.0],
            }]
        );

        move_mouse(&mut device, &mut ui, [40.0, 45.0], env);
        assert_eq!(
            *moves.lock().expect("moves"),
            vec![DragEvent {
                button: MouseLogicalButton::Primary,
                start_position: [15.0, 15.0],
                position: [30.0, 25.0],
                start_ray: pointer_ray([15.0, 15.0]),
                start_position_3d: [15.0, 15.0, 0.0],
                ray: pointer_ray([30.0, 25.0]),
                position_3d: Some([30.0, 25.0, 0.0]),
                delta: [15.0, 10.0],
                total_delta: [15.0, 10.0],
            }]
        );

        release_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        assert_eq!(ui.cursor_icon(), CursorIcon::Grab);
        assert_eq!(
            *ends.lock().expect("ends"),
            vec![DragEvent {
                button: MouseLogicalButton::Primary,
                start_position: [15.0, 15.0],
                position: [30.0, 25.0],
                start_ray: pointer_ray([15.0, 15.0]),
                start_position_3d: [15.0, 15.0, 0.0],
                ray: pointer_ray([30.0, 25.0]),
                position_3d: Some([30.0, 25.0, 0.0]),
                delta: [0.0, 0.0],
                total_delta: [15.0, 10.0],
            }]
        );

        // Callback-only update must return Dirty::empty() (no relayout).
        *observed.lock().expect("observed") = None;
        let updated = MovableBox {
            offset: [10.0, 20.0],
            child_size: Bounds::new(60.0, 40.0, 2.0),
            observed: Arc::clone(&observed),
            child: DragArea::new(Leaf {
            measured: child_m,
            hit_policy: HitPolicy::PASSTHROUGH,
        })
                .cursor(Some(CursorIcon::Grab))
                .dragging_cursor(Some(CursorIcon::Grabbing))
                .on_drag_move(|_| {})
                .key(3)
                .label("slider-thumb"),
        };
        ui.update(&updated, env);
        ui.layout(Bounds::new(200.0, 200.0, 5.0), env);
        assert_eq!(*observed.lock().expect("observed"), None);
    }

    #[test]
    fn drag_area_threshold_delays_start_and_upgrades_cleanly() {
        let starts = Arc::new(Mutex::new(Vec::new()));
        let moves = Arc::new(Mutex::new(Vec::new()));
        let ends = Arc::new(Mutex::new(Vec::new()));
        let cancels = Arc::new(Mutex::new(Vec::new()));

        let starts_c = Arc::clone(&starts);
        let moves_c = Arc::clone(&moves);
        let ends_c = Arc::clone(&ends);
        let cancels_c = Arc::clone(&cancels);

        let view = DragArea::new(Leaf::fixed(100.0, 100.0))
            .threshold(10.0)
            .cursor(Some(CursorIcon::Grab))
            .dragging_cursor(Some(CursorIcon::Grabbing))
            .on_drag_start(move |ev| starts_c.lock().expect("starts").push(ev))
            .on_drag_move(move |ev| moves_c.lock().expect("moves").push(ev))
            .on_drag_end(move |ev| ends_c.lock().expect("ends").push(ev))
            .on_drag_cancel(move |ev| cancels_c.lock().expect("cancels").push(ev));

        let (mut ui, env) = setup_ui(&view, Bounds::xy(100.0, 100.0));
        let mut device = DeviceEventState::default();

        // Short press+move+release below threshold stays silent.
        move_mouse(&mut device, &mut ui, [20.0, 20.0], env);
        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        move_mouse(&mut device, &mut ui, [25.0, 23.0], env);
        assert_eq!(ui.cursor_icon(), CursorIcon::Grab);
        release_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        assert!(starts.lock().expect("starts").is_empty());
        assert!(moves.lock().expect("moves").is_empty());
        assert!(ends.lock().expect("ends").is_empty());
        assert!(cancels.lock().expect("cancels").is_empty());

        // Move crossing threshold fires start (zero delta) + initial move (displacement).
        move_mouse(&mut device, &mut ui, [20.0, 20.0], env);
        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        move_mouse(&mut device, &mut ui, [32.0, 20.0], env);
        assert_eq!(ui.cursor_icon(), CursorIcon::Grabbing);
        assert_eq!(
            *starts.lock().expect("starts"),
            vec![DragEvent {
                button: MouseLogicalButton::Primary,
                start_position: [20.0, 20.0],
                position: [20.0, 20.0],
                start_ray: pointer_ray([20.0, 20.0]),
                start_position_3d: [20.0, 20.0, 0.0],
                ray: pointer_ray([20.0, 20.0]),
                position_3d: Some([20.0, 20.0, 0.0]),
                delta: [0.0, 0.0],
                total_delta: [0.0, 0.0],
            }]
        );
        assert_eq!(
            *moves.lock().expect("moves"),
            vec![DragEvent {
                button: MouseLogicalButton::Primary,
                start_position: [20.0, 20.0],
                position: [32.0, 20.0],
                start_ray: pointer_ray([20.0, 20.0]),
                start_position_3d: [20.0, 20.0, 0.0],
                ray: pointer_ray([32.0, 20.0]),
                position_3d: Some([32.0, 20.0, 0.0]),
                delta: [12.0, 0.0],
                total_delta: [12.0, 0.0],
            }]
        );

        move_mouse(&mut device, &mut ui, [37.0, 25.0], env);
        assert_eq!(moves.lock().expect("moves").len(), 2);
        assert_eq!(moves.lock().expect("moves")[1].delta, [5.0, 5.0]);
        assert_eq!(moves.lock().expect("moves")[1].total_delta, [17.0, 5.0]);

        release_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        assert_eq!(ends.lock().expect("ends").len(), 1);
        assert_eq!(ends.lock().expect("ends")[0].total_delta, [17.0, 5.0]);
    }

    #[test]
    fn moving_widget_during_drag_has_zero_oscillation() {
        let widget_offset = Arc::new(Mutex::new([100.0_f32, 100.0_f32]));
        let moves = Arc::new(Mutex::new(Vec::new()));
        let ends = Arc::new(Mutex::new(Vec::new()));
        let observed = Arc::new(Mutex::new(None));

        let build_view = || {
            let offset_c = Arc::clone(&widget_offset);
            let moves_c = Arc::clone(&moves);
            let ends_c = Arc::clone(&ends);
            let current = *widget_offset.lock().expect("offset");
            MovableBox {
                offset: current,
                child_size: Bounds::xy(50.0, 50.0),
                observed: Arc::clone(&observed),
                child: DragArea::new(Leaf::fixed(50.0, 50.0))
                    .on_drag_move(move |ev| {
                        let mut off = offset_c.lock().expect("offset");
                        off[0] += ev.delta[0];
                        off[1] += ev.delta[1];
                        moves_c.lock().expect("moves").push(ev);
                    })
                    .on_drag_end(move |ev| ends_c.lock().expect("ends").push(ev)),
            }
        };

        let root_bounds = Bounds::xy(500.0, 500.0);
        let (mut ui, env) = setup_ui(&build_view(), root_bounds);
        let mut device = DeviceEventState::default();

        // Press at screen [120, 110] -> local [20, 10].
        move_mouse(&mut device, &mut ui, [120.0, 110.0], env);
        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);

        // Step 1: move to [135, 115] (+15, +5). Widget moves to [115, 105].
        move_mouse(&mut device, &mut ui, [135.0, 115.0], env);
        ui.update(&build_view(), env);
        ui.layout(root_bounds, env);

        // Step 2: move to [145, 120] (+10, +5). Widget moves to [125, 110].
        move_mouse(&mut device, &mut ui, [145.0, 120.0], env);
        ui.update(&build_view(), env);
        ui.layout(root_bounds, env);

        // Step 3: move to [150, 130] (+5, +10). Widget moves to [130, 120].
        move_mouse(&mut device, &mut ui, [150.0, 130.0], env);
        ui.update(&build_view(), env);
        ui.layout(root_bounds, env);

        // Release at [150, 130] after widget translated to [130, 120].
        release_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);

        let recorded_moves = moves.lock().expect("moves");
        assert_eq!(recorded_moves.len(), 3);
        assert_vec2_approx(recorded_moves[0].delta, [15.0, 5.0]);
        assert_vec2_approx(recorded_moves[0].total_delta, [15.0, 5.0]);
        assert_vec2_approx(recorded_moves[1].delta, [10.0, 5.0]);
        assert_vec2_approx(recorded_moves[1].total_delta, [25.0, 10.0]);
        assert_vec2_approx(recorded_moves[2].delta, [5.0, 10.0]);
        assert_vec2_approx(recorded_moves[2].total_delta, [30.0, 20.0]);

        assert_vec2_approx(*widget_offset.lock().expect("offset"), [130.0, 120.0]);

        let recorded_ends = ends.lock().expect("ends");
        assert_eq!(recorded_ends.len(), 1);
        assert_vec2_approx(recorded_ends[0].delta, [0.0, 0.0]);
        assert_vec2_approx(recorded_ends[0].total_delta, [30.0, 20.0]);
    }

    #[test]
    fn drag_area_cancel_on_capture_lost_and_disabled_transition() {
        let cancels = Arc::new(Mutex::new(Vec::new()));
        let make_view = |disabled: bool, threshold: f32| {
            let cancels_c = Arc::clone(&cancels);
            DragArea::new(Leaf::fixed(100.0, 100.0))
                .threshold(threshold)
                .disabled(disabled)
                .cursor(Some(CursorIcon::Grab))
                .dragging_cursor(Some(CursorIcon::Grabbing))
                .on_drag_cancel(move |ev| cancels_c.lock().expect("cancels").push(ev))
        };

        let (mut ui, env) = setup_ui(&make_view(false, 0.0), Bounds::xy(100.0, 100.0));
        let mut device = DeviceEventState::default();

        // 1. CaptureLost during active drag fires on_drag_cancel with delta = [0, 0].
        move_mouse(&mut device, &mut ui, [10.0, 10.0], env);
        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        move_mouse(&mut device, &mut ui, [25.0, 30.0], env);
        let _ = ui.window_focus(false, env);
        let _ = ui.window_focus(true, env);

        assert_eq!(
            *cancels.lock().expect("cancels"),
            vec![DragEvent {
                button: MouseLogicalButton::Primary,
                start_position: [10.0, 10.0],
                position: [25.0, 30.0],
                start_ray: pointer_ray([10.0, 10.0]),
                start_position_3d: [10.0, 10.0, 0.0],
                ray: pointer_ray([25.0, 30.0]),
                position_3d: Some([25.0, 30.0, 0.0]),
                delta: [0.0, 0.0],
                total_delta: [15.0, 20.0],
            }]
        );

        // 2. disabled: false -> true during active drag fires on_drag_cancel once.
        release_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        move_mouse(&mut device, &mut ui, [10.0, 10.0], env);
        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        move_mouse(&mut device, &mut ui, [18.0, 14.0], env);
        ui.update(&make_view(true, 0.0), env);
        let _ = ui.sync_input_state(env);
        assert_eq!(ui.cursor_icon(), CursorIcon::Default);
        assert_eq!(cancels.lock().expect("cancels").len(), 2);
        assert_eq!(cancels.lock().expect("cancels")[1].delta, [0.0, 0.0]);
        assert_eq!(cancels.lock().expect("cancels")[1].total_delta, [8.0, 4.0]);

        // Subsequent focus loss must NOT double-fire cancel.
        let _ = ui.window_focus(false, env);
        assert_eq!(cancels.lock().expect("cancels").len(), 2);

        // 3. Pending (below threshold) cancels quietly without firing on_drag_cancel.
        let _ = ui.window_focus(true, env);
        ui.update(&make_view(false, 20.0), env);
        release_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        move_mouse(&mut device, &mut ui, [10.0, 10.0], env);
        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        let _ = ui.window_focus(false, env);
        assert_eq!(cancels.lock().expect("cancels").len(), 2);
    }

    #[test]
    fn drag_area_respects_button_filter_hit_shape_and_sanitizes_threshold() {
        let starts = Arc::new(Mutex::new(Vec::new()));
        let starts_c = Arc::clone(&starts);

        let view = DragArea::with_hit_shape(Leaf::fixed(100.0, 100.0), ShapeStyle::circle())
            .button(MouseLogicalButton::Secondary)
            .threshold(-5.0)
            .on_drag_start(move |ev| starts_c.lock().expect("starts").push(ev));

        let (mut ui, env) = setup_ui(&view, Bounds::xy(100.0, 100.0));
        let mut device = DeviceEventState::default();

        // Corner outside circle does not start drag.
        move_mouse(&mut device, &mut ui, [2.0, 2.0], env);
        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Right, env);
        release_mouse(&mut device, &mut ui, PhysicalMouseButton::Right, env);
        assert!(starts.lock().expect("starts").is_empty());

        // Primary button inside circle is ignored.
        move_mouse(&mut device, &mut ui, [50.0, 50.0], env);
        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        release_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        assert!(starts.lock().expect("starts").is_empty());

        // Secondary button inside circle starts immediately (negative threshold sanitized to 0).
        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Right, env);
        assert_eq!(starts.lock().expect("starts").len(), 1);
        assert_eq!(
            starts.lock().expect("starts")[0].button,
            MouseLogicalButton::Secondary
        );
    }

    #[derive(Clone)]
    struct DragStateVisual {
        state: DragState,
        tag: u32,
        paints: Arc<Mutex<Vec<(DragState, u32)>>>,
    }

    impl PartialEq for DragStateVisual {
        fn eq(&self, other: &Self) -> bool {
            self.state == other.state && self.tag == other.tag
        }
    }

    impl Visual for DragStateVisual {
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
    fn drag_area_visual_state_transitions_cancel_disabled_and_cache_hit() {
        let paints = Arc::new(Mutex::new(Vec::new()));
        let make_view = |disabled: bool, tag: u32| {
            let paints_c = Arc::clone(&paints);
            DragArea::new(Leaf::fixed(100.0, 100.0))
                .threshold(10.0)
                .disabled(disabled)
                .visual(move |state| DragStateVisual {
                    state,
                    tag,
                    paints: Arc::clone(&paints_c),
                })
        };

        let bounds = Bounds::xy(100.0, 100.0);
        let (mut ui, env) = setup_ui(&make_view(false, 1), bounds);
        let _ = ui.render(env).expect("initial render");
        assert_eq!(
            *paints.lock().expect("paints"),
            vec![(DragState::default(), 1)]
        );

        // Fresh closure yielding equal visual -> PartialEq cache hit, no repaint.
        ui.update(&make_view(false, 1), env);
        let _ = ui.render(env).expect("cached render");
        assert_eq!(paints.lock().expect("paints").len(), 1);

        let mut device = DeviceEventState::default();

        // 1. Hover -> Idle + hovered.
        move_mouse(&mut device, &mut ui, [20.0, 20.0], env);
        let _ = ui.render(env).expect("hover render");
        assert_eq!(
            paints.lock().expect("paints").last().copied(),
            Some((
                DragState {
                    hovered: true,
                    ..DragState::default()
                },
                1,
            ))
        );

        // 2. Press -> Pending.
        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        let _ = ui.render(env).expect("pending render");
        assert_eq!(
            paints.lock().expect("paints").last().copied(),
            Some((
                DragState {
                    hovered: true,
                    pending: true,
                    ..DragState::default()
                },
                1,
            ))
        );

        // 3. Move past threshold -> Dragging.
        move_mouse(&mut device, &mut ui, [35.0, 20.0], env);
        let _ = ui.render(env).expect("dragging render");
        assert_eq!(
            paints.lock().expect("paints").last().copied(),
            Some((
                DragState {
                    hovered: true,
                    dragging: true,
                    ..DragState::default()
                },
                1,
            ))
        );

        // 4. Release -> Idle (still hovered).
        release_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        let _ = ui.render(env).expect("release render");
        assert_eq!(
            paints.lock().expect("paints").last().copied(),
            Some((
                DragState {
                    hovered: true,
                    ..DragState::default()
                },
                1,
            ))
        );

        // 5. CaptureLost during active drag resets dragging/pending to false.
        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        move_mouse(&mut device, &mut ui, [55.0, 20.0], env);
        let _ = ui.render(env).expect("dragging 2 render");
        assert!(paints.lock().expect("paints").last().expect("state").0.dragging);

        let _ = ui.window_focus(false, env);
        let _ = ui.render(env).expect("capture-lost render");
        let after_cancel = paints.lock().expect("paints").last().expect("state").0;
        assert!(!after_cancel.dragging);
        assert!(!after_cancel.pending);

        let _ = ui.window_focus(true, env);
        release_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);

        // 6. Disabled transition clears hovered/pending/dragging and sets disabled: true.
        move_mouse(&mut device, &mut ui, [20.0, 20.0], env);
        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        move_mouse(&mut device, &mut ui, [35.0, 20.0], env);
        ui.update(&make_view(true, 1), env);
        let _ = ui.render(env).expect("disabled render");
        assert_eq!(
            paints.lock().expect("paints").last().copied(),
            Some((
                DragState {
                    disabled: true,
                    ..DragState::default()
                },
                1,
            ))
        );
    }

    #[test]
    fn drag_area_visual_auto_hit_test_and_clip() {
        use crate::function::HoverArea;
        use crate::model::Color;
        use matcha_better_tree::widget::Presence;

        let starts = Arc::new(Mutex::new(0usize));
        let child_hovers = Arc::new(Mutex::new(Vec::<Presence>::new()));

        let make_view = |clip: bool| {
            let starts_c = Arc::clone(&starts);
            let hovers_c = Arc::clone(&child_hovers);
            DragArea::new(
                HoverArea::new(Leaf::fixed(100.0, 100.0))
                    .on_hover_change(move |p| hovers_c.lock().expect("hovers").push(p)),
            )
            .threshold(15.0)
            .visual(|state| {
                let color = if state.dragging {
                    Color::BLACK
                } else {
                    Color::WHITE
                };
                ShapeStyle::circle().fill(color)
            })
            .clip(clip)
            .on_drag_start(move |_| *starts_c.lock().expect("starts") += 1)
        };

        let bounds = Bounds::xy(100.0, 100.0);
        let (mut ui, env) = setup_ui(&make_view(true), bounds);
        let scene = ui.render(env).expect("clipped render");
        assert_eq!(scene.phases[0].objects.len(), 1);
        assert_eq!(scene.pixel_masks.len(), 1);

        let mut device = DeviceEventState::default();
        // Corner (2, 2) outside circle visual is clipped for both DragArea and child HoverArea.
        move_mouse(&mut device, &mut ui, [2.0, 2.0], env);
        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        move_mouse(&mut device, &mut ui, [30.0, 2.0], env);
        release_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        assert_eq!(*starts.lock().expect("starts"), 0);
        assert!(child_hovers.lock().expect("hovers").is_empty());

        // Center (50, 50) inside circle visual hovers child and starts drag when moved past threshold.
        move_mouse(&mut device, &mut ui, [50.0, 50.0], env);
        assert_eq!(
            *child_hovers.lock().expect("hovers"),
            vec![Presence::Direct]
        );
        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        move_mouse(&mut device, &mut ui, [70.0, 50.0], env);
        release_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        assert_eq!(*starts.lock().expect("starts"), 1);

        // Disabling clip clears pixel masks.
        ui.update(&make_view(false), env);
        let unclipped = ui.render(env).expect("unclipped render");
        assert!(unclipped.pixel_masks.is_empty());
    }

    #[test]
    fn drag_area_ignores_press_bubbled_from_unclipped_descendant_outside_hit_shape() {
        let starts = Arc::new(Mutex::new(0usize));
        let starts_c = Arc::clone(&starts);

        // Unclipped DragArea with circle hit shape wrapping an opaque full-rect child:
        // corner [2, 2] hits the child and bubbles to DragArea, which must not arm.
        let view = DragArea::with_hit_shape(
            Leaf {
                measured: Measured::exact(Bounds::xy(100.0, 100.0)),
                hit_policy: HitPolicy::OPAQUE,
            },
            ShapeStyle::circle(),
        )
        .on_drag_start(move |_| *starts_c.lock().expect("starts") += 1);

        let (mut ui, env) = setup_ui(&view, Bounds::xy(100.0, 100.0));
        let mut device = DeviceEventState::default();

        move_mouse(&mut device, &mut ui, [2.0, 2.0], env);
        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        move_mouse(&mut device, &mut ui, [50.0, 50.0], env);
        release_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        assert_eq!(*starts.lock().expect("starts"), 0);

        // Pressing inside the circle still starts a drag.
        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        assert_eq!(*starts.lock().expect("starts"), 1);
    }

    #[test]
    fn drag_area_lets_wheel_events_bubble_to_scroll_view_and_keeps_drag_active() {
        use crate::function::{ScrollOffset, ScrollView};
        use matcha_window::event::device_event::mouse_input::ScrollDelta;

        let scrolls = Arc::new(Mutex::new(Vec::<ScrollOffset>::new()));
        let moves = Arc::new(Mutex::new(Vec::<DragEvent>::new()));
        let ends = Arc::new(Mutex::new(Vec::<DragEvent>::new()));
        let scrolls_c = Arc::clone(&scrolls);
        let moves_c = Arc::clone(&moves);
        let ends_c = Arc::clone(&ends);

        let view = ScrollView::new(
            DragArea::new(Leaf::fixed(100.0, 400.0))
                .on_drag_move(move |ev| moves_c.lock().expect("moves").push(ev))
                .on_drag_end(move |ev| ends_c.lock().expect("ends").push(ev)),
        )
        .on_scroll(move |m| scrolls_c.lock().expect("scrolls").push(m.offset));

        let (mut ui, env) = setup_ui(&view, Bounds::xy(100.0, 100.0));
        let mut device = DeviceEventState::default();

        move_mouse(&mut device, &mut ui, [20.0, 20.0], env);
        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);

        // Wheel during active drag bubbles through DragArea to ancestor ScrollView.
        let wheel = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ScrollRaw {
                    delta: ScrollDelta::PixelDelta([0.0, -40.0]),
                }),
            }))
            .expect("wheel event");
        let eff = ui.input(&wheel, env);
        assert_eq!(eff.propagation, Propagation::Stop);
        assert_eq!(
            *scrolls.lock().expect("scrolls"),
            vec![ScrollOffset::new(0.0, 40.0)]
        );

        // Engine preserves exclusive drag capture across wheel events: move & release still work.
        move_mouse(&mut device, &mut ui, [35.0, 25.0], env);
        release_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        assert_eq!(moves.lock().expect("moves").len(), 1);
        assert_eq!(ends.lock().expect("ends").len(), 1);
    }

    #[test]
    fn drag_area_disabled_transition_uses_previous_cancel_callback() {
        let cancels = Arc::new(Mutex::new(Vec::<DragEvent>::new()));
        let cancels_c = Arc::clone(&cancels);

        let active_view = DragArea::new(Leaf::fixed(100.0, 100.0))
            .on_drag_cancel(move |ev| cancels_c.lock().expect("cancels").push(ev));
        let disabled_without_cb = DragArea::new(Leaf::fixed(100.0, 100.0)).disabled(true);

        let (mut ui, env) = setup_ui(&active_view, Bounds::xy(100.0, 100.0));
        let mut device = DeviceEventState::default();

        move_mouse(&mut device, &mut ui, [10.0, 10.0], env);
        press_mouse(&mut device, &mut ui, PhysicalMouseButton::Left, env);
        move_mouse(&mut device, &mut ui, [25.0, 20.0], env);

        // Even though the disabled view omits `on_drag_cancel`, the existing callback is invoked.
        ui.update(&disabled_without_cb, env);
        assert_eq!(cancels.lock().expect("cancels").len(), 1);
        assert_eq!(cancels.lock().expect("cancels")[0].total_delta, [15.0, 10.0]);
    }
}
