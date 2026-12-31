//! Passive pointer hover and movement observer ([`HoverArea`], [`HoverState`], and [`HoverEvent`]).
//!
//! `HoverArea` is a single-child wrapper (headless by default, or optionally decorated with
//! a state-driven [`HoverArea::visual`] and [`HoverArea::clip`]) that reports hover
//! [`Presence`] changes, streams widget-local pointer coordinates while hovered, and
//! optionally sets a declarative [`CursorIcon`]. It never captures the pointer or stops event
//! propagation, so nested or enclosing click, drag, and scroll wrappers compose freely.

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Extent};
use matcha_better_tree::widget::{
    CursorIcon, DeviceEvent, Dirty, Draw, HitPolicy, InputEffect, InputPolicy, MouseRay, Presence,
    TreeContext, View, Widget, WidgetEvent, WidgetInput, WidgetRender,
};
use matcha_window::event::device_event::{DeviceEventData, MouseInput};

use crate::model::{EmptyVisual, ShapeStyle, Visual};

use super::SharedCallback;
use super::visual_slot::{VisualResolver, VisualSlot};

/// Interaction state passed to a [`HoverArea::visual`] resolver.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct HoverState {
    /// `true` while the pointer is hovering over this `HoverArea` or any descendant.
    pub hovered: bool,
}

/// Pointer movement in the local coordinates of the observing [`HoverArea`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoverEvent {
    /// Local pointer ray, including when only a descendant was hit.
    pub ray: MouseRay,
    /// Intersection with the local XY plane, if any.
    pub position: Option<[f32; 2]>,
    /// Intersection with this area's own hit shape. A descendant may be
    /// hovered even when the ray misses this shape.
    pub position_3d: Option<[f32; 3]>,
}

/// Single-child wrapper that observes pointer hover presence, local pointer movement,
/// optional declarative cursor icon, and optional state-driven visuals without consuming events.
#[derive(Clone)]
pub struct HoverArea<V: View, M: Visual = ShapeStyle, R: Visual = EmptyVisual> {
    child: V,
    hit_shape: Option<M>,
    visual: Option<VisualResolver<HoverState, R>>,
    clip: bool,
    cursor: Option<CursorIcon>,
    on_hover_change: Option<SharedCallback<Presence>>,
    on_pointer_move: Option<SharedCallback<HoverEvent>>,
    key: Option<u64>,
    label: Option<String>,
}

impl<V: View> HoverArea<V, ShapeStyle, EmptyVisual> {
    /// Creates a `HoverArea` with a default rectangular hit shape covering its layout bounds
    /// (or the resolved [`Self::visual`] shape when one is attached).
    #[must_use]
    pub fn new(child: V) -> Self {
        Self::from_child(child, None)
    }
}

impl<V: View, M: Visual> HoverArea<V, M, EmptyVisual> {
    /// Creates a `HoverArea` whose pointer hit region is explicitly defined by `hit_shape`.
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
            cursor: None,
            on_hover_change: None,
            on_pointer_move: None,
            key: None,
            label: None,
        }
    }
}

impl<V: View, M: Visual, R: Visual> HoverArea<V, M, R> {
    /// Attaches a state-driven [`Visual`] resolver painted behind the child.
    ///
    /// When no explicit hit shape was set via [`HoverArea::with_hit_shape`], the resolved
    /// visual also defines the pointer hit-test shape and optional clip mask. If the visual
    /// changes shape geometry on hover, specify a stable explicit [`HoverArea::with_hit_shape`]
    /// to avoid boundary flicker.
    #[must_use]
    pub fn visual<R2: Visual>(
        self,
        resolver: impl Fn(HoverState) -> R2 + utils::MaybeSendSync + 'static,
    ) -> HoverArea<V, M, R2> {
        HoverArea {
            child: self.child,
            hit_shape: self.hit_shape,
            visual: Some(Arc::new(resolver)),
            clip: self.clip,
            cursor: self.cursor,
            on_hover_change: self.on_hover_change,
            on_pointer_move: self.on_pointer_move,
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

    /// Sets the declarative cursor icon shown while hovered.
    #[must_use]
    pub fn cursor(mut self, cursor: CursorIcon) -> Self {
        self.cursor = Some(cursor);
        self
    }

    /// Sets or clears the optional declarative cursor icon shown while hovered.
    #[must_use]
    pub fn cursor_opt(mut self, cursor: Option<CursorIcon>) -> Self {
        self.cursor = cursor;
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

    /// Reports pointer moves while this widget or a descendant is hovered,
    /// even when the ray misses the local XY plane. Use [`HoverEvent::position`]
    /// for planar coordinates or [`HoverEvent::position_3d`] for the shape hit.
    #[must_use]
    pub fn on_pointer_move(
        mut self,
        handler: impl Fn(HoverEvent) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_pointer_move = Some(Arc::new(handler));
        self
    }

    view_builders!(key, label);
}

impl<V: View + fmt::Debug, M: Visual + fmt::Debug, R: Visual> fmt::Debug for HoverArea<V, M, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HoverArea")
            .field("child", &self.child)
            .field("hit_shape", &self.hit_shape)
            .field("has_visual", &self.visual.is_some())
            .field("clip", &self.clip)
            .field("cursor", &self.cursor)
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl<V: View, M: Visual, R: Visual> View for HoverArea<V, M, R> {
    type W = HoverAreaWidget<V, M, R>;
    type ChildData = ();

    view_metadata!();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            let clip_changed =
                widget.clip != self.clip || (self.clip && widget.hit_shape != self.hit_shape);
            let hit_changed = widget.hit_shape != self.hit_shape;
            widget.hit_shape = self.hit_shape.clone();
            widget.clip = self.clip;
            widget.cursor = self.cursor;
            widget.on_hover_change = self.on_hover_change.clone();
            widget.on_pointer_move = self.on_pointer_move.clone();
            let mut visual_dirty = widget.visual.sync_resolver(
                self.visual.clone(),
                HoverState {
                    hovered: widget.hovered,
                },
            );
            if hit_changed {
                visual_dirty |= Dirty::BOUNDS;
            }
            let dirty = if clip_changed {
                visual_dirty | Dirty::RENDER
            } else {
                visual_dirty
            };
            (widget, dirty)
        } else {
            (
                Box::new(HoverAreaWidget::<V, M, R> {
                    hit_shape: self.hit_shape.clone(),
                    visual: VisualSlot::build(self.visual.clone(), HoverState { hovered: false }),
                    clip: self.clip,
                    cursor: self.cursor,
                    on_hover_change: self.on_hover_change.clone(),
                    on_pointer_move: self.on_pointer_move.clone(),
                    hovered: false,
                    _marker: PhantomData,
                }),
                Dirty::empty(),
            )
        };
        ctx.children(|children| children.child(&self.child));
        (widget, dirty)
    }
}

pub struct HoverAreaWidget<V: View, M: Visual, R: Visual> {
    hit_shape: Option<M>,
    visual: VisualSlot<HoverState, R>,
    clip: bool,
    cursor: Option<CursorIcon>,
    on_hover_change: Option<SharedCallback<Presence>>,
    on_pointer_move: Option<SharedCallback<HoverEvent>>,
    hovered: bool,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View, M: Visual, R: Visual> Widget for HoverAreaWidget<V, M, R> {
    type V = HoverArea<V, M, R>;
}

impl<V: View, M: Visual, R: Visual> WidgetInput for HoverAreaWidget<V, M, R> {
    fn hit_bounds(&self, bounds: Bounds) -> Extent {
        self.visual.hit_bounds(self.hit_shape.as_ref(), bounds)
    }

    fn input(&mut self, bounds: Bounds, event: &DeviceEvent, ctx: &mut Context<'_>) -> InputEffect {
        if self.hovered
            && matches!(
                event.event(),
                DeviceEventData::MouseInput {
                    event: None | Some(MouseInput::Moved { .. }),
                    ..
                }
            )
            && let Some(cb) = &self.on_pointer_move
            && let Some(ray) = event.mouse_ray()
        {
            cb(HoverEvent {
                ray,
                position: ray.intersect_xy(),
                position_3d: self
                    .hit_test(bounds, ray, ctx)
                    .map(|t| ray.point_at(t).into()),
            });
        }
        InputEffect::default()
    }

    fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
        if let WidgetEvent::HoverChanged(presence) = event {
            self.hovered = presence.is_within();
            if let Some(cb) = &self.on_hover_change {
                cb(presence);
            }
            return self.visual.sync_state(HoverState {
                hovered: self.hovered,
            });
        }
        Dirty::empty()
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
        self.cursor
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> Option<f32> {
        self.visual
            .hit_test_with(self.hit_shape.as_ref(), bounds, ray, ctx)
    }
}

impl<V: View, M: Visual, R: Visual> WidgetRender for HoverAreaWidget<V, M, R> {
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
    use crate::test_support::setup_ui;
    use matcha_better_tree::metrics::{Constraints, Measured, Position};
    use matcha_better_tree::widget::{Children, LayoutEffect, MeasureChildren};
    use nalgebra::Matrix4;
    use std::sync::{Arc, Mutex};

    use matcha_better_tree::StandaloneUi;
    use matcha_better_tree::env::FrameEnv;
    use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
    use matcha_window::event::device_event::{DeviceEventState, ElementState};
    use nalgebra::Vector3;

    use crate::function::ClickArea;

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

    struct OffsetBox<V: View> {
        offset: [f32; 2],
        child_size: Bounds,
        observed: Arc<Mutex<Option<Measured>>>,
        child: V,
    }

    impl<V: View> View for OffsetBox<V> {
        type W = OffsetBoxWidget<V>;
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
                    Box::new(OffsetBoxWidget::<V> {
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

    struct OffsetBoxWidget<V: View> {
        offset: [f32; 2],
        child_size: Bounds,
        observed: Arc<Mutex<Option<Measured>>>,
        _marker: PhantomData<fn() -> V>,
    }

    impl<V: View> Widget for OffsetBoxWidget<V> {
        type V = OffsetBox<V>;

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

    impl<V: View> WidgetInput for OffsetBoxWidget<V> {}

    impl<V: View> WidgetRender for OffsetBoxWidget<V> {}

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
            .expect("move event");
        let _ = ui.input(&ev, env);
    }

    #[test]
    fn hover_area_tracks_presence_local_moves_cursor_and_metadata() {
        let hovers = Arc::new(Mutex::new(Vec::new()));
        let moves = Arc::new(Mutex::new(Vec::new()));
        let observed = Arc::new(Mutex::new(None));

        let child_m = Measured::new(
            Bounds::new(10.0, 12.0, 1.0),
            Bounds::new(50.0, 40.0, 2.5),
            Bounds::new(90.0, 80.0, 4.0),
        );
        let hovers_c = Arc::clone(&hovers);
        let moves_c = Arc::clone(&moves);

        let hover = HoverArea::new(Leaf {
            measured: child_m,
            hit_policy: HitPolicy::PASSTHROUGH,
        })
        .cursor(CursorIcon::Crosshair)
        .on_hover_change(move |p| hovers_c.lock().expect("hovers").push(p))
        .on_pointer_move(move |event| moves_c.lock().expect("moves").push(event))
        .key(11)
        .label("hover-zone");

        assert_eq!(View::key(&hover), Some(11));
        assert_eq!(View::label(&hover), Some("hover-zone"));

        let root = OffsetBox {
            offset: [20.0, 30.0],
            child_size: Bounds::new(50.0, 40.0, 2.5),
            observed: Arc::clone(&observed),
            child: hover,
        };
        let (mut ui, env) = setup_ui(&root, Bounds::new(200.0, 200.0, 5.0));

        assert_eq!(*observed.lock().expect("observed"), Some(child_m));
        let scene = ui.render(env).expect("render");
        assert!(scene.phases[0].objects.is_empty());

        let mut device = DeviceEventState::default();
        // Outside hover zone: no hover, no move callback, default cursor.
        move_mouse(&mut device, &mut ui, [5.0, 5.0], env);
        assert!(hovers.lock().expect("hovers").is_empty());
        assert!(moves.lock().expect("moves").is_empty());
        assert_eq!(ui.cursor_icon(), CursorIcon::Default);

        // Enter & move inside: widget-local coordinates subtract offset [20, 30].
        move_mouse(&mut device, &mut ui, [35.0, 45.0], env);
        assert_eq!(ui.cursor_icon(), CursorIcon::Crosshair);
        assert_eq!(*hovers.lock().expect("hovers"), vec![Presence::Direct]);
        let first = moves.lock().expect("moves")[0];
        assert_eq!(first.position, Some([15.0, 15.0]));
        assert_eq!(first.position_3d, Some([15.0, 15.0, 0.0]));
        assert_eq!(first.ray.intersect_xy(), first.position);

        move_mouse(&mut device, &mut ui, [40.0, 55.0], env);
        assert_eq!(moves.lock().expect("moves")[1].position, Some([20.0, 25.0]));

        // Clearing cursor via cursor_opt + callback update returns Dirty::empty() (no relayout).
        *observed.lock().expect("observed") = None;
        let updated = OffsetBox {
            offset: [20.0, 30.0],
            child_size: Bounds::new(50.0, 40.0, 2.5),
            observed: Arc::clone(&observed),
            child: HoverArea::new(Leaf {
                measured: child_m,
                hit_policy: HitPolicy::PASSTHROUGH,
            })
            .cursor_opt(None)
            .on_hover_change(|_| {})
            .on_pointer_move(|_| {})
            .key(11)
            .label("hover-zone"),
        };
        ui.update(&updated, env);
        ui.layout(Bounds::new(200.0, 200.0, 5.0), env);
        assert_eq!(*observed.lock().expect("observed"), None);
        let _ = ui.sync_input_state(env);
        assert_eq!(ui.cursor_icon(), CursorIcon::Default);

        // Leave: hover transitions to None, no move reported.
        move_mouse(&mut device, &mut ui, [180.0, 180.0], env);
        assert_eq!(moves.lock().expect("moves").len(), 2);
    }

    #[test]
    fn hover_area_passes_clicks_through_and_reports_descendant_presence() {
        let clicks = Arc::new(Mutex::new(0usize));
        let hovers = Arc::new(Mutex::new(Vec::new()));
        let moves = Arc::new(Mutex::new(Vec::new()));
        let clicks_c = Arc::clone(&clicks);
        let hovers_c = Arc::clone(&hovers);
        let moves_c = Arc::clone(&moves);

        let view = HoverArea::new(
            ClickArea::new(Leaf::fixed(80.0, 80.0))
                .on_click(move |_| *clicks_c.lock().expect("clicks") += 1),
        )
        .on_hover_change(move |p| hovers_c.lock().expect("hovers").push(p))
        .on_pointer_move(move |event| moves_c.lock().expect("moves").push(event.position));

        let (mut ui, env) = setup_ui(&view, Bounds::xy(80.0, 80.0));
        let mut device = DeviceEventState::default();

        move_mouse(&mut device, &mut ui, [20.0, 25.0], env);
        assert_eq!(*hovers.lock().expect("hovers"), vec![Presence::Descendant]);
        assert_eq!(*moves.lock().expect("moves"), vec![Some([20.0, 25.0])]);

        let press = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Pressed(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("press");
        let _ = ui.input(&press, env);

        let release = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Released(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("release");
        let _ = ui.input(&release, env);

        assert_eq!(*clicks.lock().expect("clicks"), 1);
    }

    #[test]
    fn hover_area_respects_custom_hit_shape() {
        let hovers = Arc::new(Mutex::new(Vec::new()));
        let moves = Arc::new(Mutex::new(Vec::new()));
        let hovers_c = Arc::clone(&hovers);
        let moves_c = Arc::clone(&moves);

        let view = HoverArea::with_hit_shape(Leaf::fixed(100.0, 100.0), ShapeStyle::circle())
            .on_hover_change(move |p| hovers_c.lock().expect("hovers").push(p))
            .on_pointer_move(move |event| moves_c.lock().expect("moves").push(event.position_3d));

        let (mut ui, env) = setup_ui(&view, Bounds::xy(100.0, 100.0));
        let mut device = DeviceEventState::default();

        // Corner outside inscribed circle does not hover or fire moves.
        move_mouse(&mut device, &mut ui, [2.0, 2.0], env);
        assert!(hovers.lock().expect("hovers").is_empty());
        assert!(moves.lock().expect("moves").is_empty());

        // Inside circle hovers and fires move.
        move_mouse(&mut device, &mut ui, [50.0, 50.0], env);
        assert_eq!(*hovers.lock().expect("hovers"), vec![Presence::Direct]);
        assert_eq!(*moves.lock().expect("moves"), vec![Some([50.0, 50.0, 0.0])]);
    }

    #[test]
    fn descendant_hover_does_not_substitute_the_child_hit_for_the_area_hit() {
        let (send, moves) = std::sync::mpsc::channel();
        let view = HoverArea::with_hit_shape(
            ClickArea::new(Leaf::fixed(100., 100.)),
            ShapeStyle::circle(),
        )
        .on_pointer_move(move |event| send.send(event).unwrap());
        let (mut ui, env) = setup_ui(&view, Bounds::xy(100., 100.));
        move_mouse(&mut DeviceEventState::default(), &mut ui, [2., 2.], env);
        let event = moves.try_recv().unwrap();
        assert_eq!(event.position, Some([2., 2.]));
        assert_eq!(event.position_3d, None);
    }

    #[test]
    fn side_face_hover_reports_the_hit_even_without_an_xy_intersection() {
        #[derive(Clone, PartialEq)]
        struct Side;
        impl Visual for Side {
            fn paint(&self, _: Bounds, _: &mut Context, _: &mut crate::model::PaintSink) {}

            fn hit_test(&self, _: Bounds, ray: MouseRay, _: &mut Context) -> Option<f32> {
                Some(-ray.origin.x / ray.direction.x)
            }
        }

        let (send, moves) = std::sync::mpsc::channel();
        let view = HoverArea::with_hit_shape(Leaf::fixed(100., 100.), Side)
            .on_pointer_move(move |event| send.send(event).unwrap());
        let (mut ui, env) = setup_ui(&view, Bounds::new(100., 100., 40.));
        let event = DeviceEventState::default()
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved {
                    position: [12., 8.],
                }),
            }))
            .unwrap();
        // Screen depth maps to local X, screen X to local Z.
        let transform = Matrix4::new(
            0., 0., 1., -4., 0., 1., 0., 0., 1., 0., 0., 0., 0., 0., 0., 1.,
        );
        let _ = ui.input(&event.to_local(Some(&transform)), env);
        let event = moves.try_recv().unwrap();
        assert_eq!(event.ray.direction, Vector3::x());
        assert_eq!(event.position, None);
        assert_eq!(event.position_3d, Some([0., 8., 12.]));
    }

    #[derive(Clone)]
    struct HoverStateVisual {
        state: HoverState,
        tag: u32,
        paints: Arc<Mutex<Vec<(HoverState, u32)>>>,
    }

    impl PartialEq for HoverStateVisual {
        fn eq(&self, other: &Self) -> bool {
            self.state == other.state && self.tag == other.tag
        }
    }

    impl Visual for HoverStateVisual {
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
    fn hover_area_visual_state_transitions_and_partial_eq_cache_hit() {
        let paints = Arc::new(Mutex::new(Vec::new()));
        let make_view = |tag: u32| {
            let paints_c = Arc::clone(&paints);
            HoverArea::new(Leaf::fixed(80.0, 80.0)).visual(move |state| HoverStateVisual {
                state,
                tag,
                paints: Arc::clone(&paints_c),
            })
        };

        let (mut ui, env) = setup_ui(&make_view(1), Bounds::xy(80.0, 80.0));
        let _ = ui.render(env).expect("initial render");
        assert_eq!(
            *paints.lock().expect("paints"),
            vec![(HoverState { hovered: false }, 1)]
        );

        // Fresh closure yielding equal visual -> PartialEq cache hit, no repaint.
        ui.update(&make_view(1), env);
        let _ = ui.render(env).expect("cached render");
        assert_eq!(paints.lock().expect("paints").len(), 1);

        let mut device = DeviceEventState::default();
        // Enter -> repaints with hovered: true.
        move_mouse(&mut device, &mut ui, [20.0, 20.0], env);
        let _ = ui.render(env).expect("hover enter render");
        assert_eq!(
            *paints.lock().expect("paints"),
            vec![
                (HoverState { hovered: false }, 1),
                (HoverState { hovered: true }, 1),
            ]
        );

        // Moving inside without hover state change does not repaint.
        move_mouse(&mut device, &mut ui, [30.0, 30.0], env);
        let _ = ui.render(env).expect("hover move render");
        assert_eq!(paints.lock().expect("paints").len(), 2);

        // Leave -> repaints with hovered: false.
        move_mouse(&mut device, &mut ui, [120.0, 120.0], env);
        let _ = ui.render(env).expect("hover leave render");
        assert_eq!(
            *paints.lock().expect("paints"),
            vec![
                (HoverState { hovered: false }, 1),
                (HoverState { hovered: true }, 1),
                (HoverState { hovered: false }, 1),
            ]
        );

        // New resolver returning a different visual invalidates render.
        ui.update(&make_view(2), env);
        let _ = ui.render(env).expect("new tag render");
        assert_eq!(
            paints.lock().expect("paints").last().copied(),
            Some((HoverState { hovered: false }, 2))
        );
    }

    #[test]
    fn hover_area_visual_auto_hit_test_and_clip() {
        use crate::model::Color;

        let hovers = Arc::new(Mutex::new(Vec::new()));
        let clicks = Arc::new(Mutex::new(0usize));

        let make_view = |clip: bool| {
            let hovers_c = Arc::clone(&hovers);
            let clicks_c = Arc::clone(&clicks);
            HoverArea::new(
                ClickArea::new(Leaf::fixed(100.0, 100.0))
                    .on_click(move |_| *clicks_c.lock().expect("clicks") += 1),
            )
            .visual(|state| {
                let color = if state.hovered {
                    Color::WHITE
                } else {
                    Color::BLACK
                };
                ShapeStyle::circle().fill(color)
            })
            .clip(clip)
            .on_hover_change(move |p| hovers_c.lock().expect("hovers").push(p))
        };

        let bounds = Bounds::xy(100.0, 100.0);
        let (mut ui, env) = setup_ui(&make_view(true), bounds);
        let scene = ui.render(env).expect("clipped render");
        assert_eq!(scene.phases[0].objects.len(), 1);
        assert_eq!(scene.pixel_masks.len(), 1);

        let mut device = DeviceEventState::default();
        // Corner (2, 2) is outside the circle visual and clipped by CLIP_OPAQUE.
        move_mouse(&mut device, &mut ui, [2.0, 2.0], env);
        let press = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Pressed(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("press");
        let _ = ui.input(&press, env);
        let release = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Released(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("release");
        let _ = ui.input(&release, env);
        assert!(hovers.lock().expect("hovers").is_empty());
        assert_eq!(*clicks.lock().expect("clicks"), 0);

        // Center (50, 50) hovers and passes click through to child ClickArea.
        move_mouse(&mut device, &mut ui, [50.0, 50.0], env);
        let press = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Pressed(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("press");
        let _ = ui.input(&press, env);
        let release = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Released(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("release");
        let _ = ui.input(&release, env);
        assert_eq!(*hovers.lock().expect("hovers"), vec![Presence::Descendant]);
        assert_eq!(*clicks.lock().expect("clicks"), 1);

        // Disabling clip clears the pixel mask.
        ui.update(&make_view(false), env);
        let unclipped = ui.render(env).expect("unclipped render");
        assert!(unclipped.pixel_masks.is_empty());
    }
}
