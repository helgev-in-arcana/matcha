//! Viewport-aware anchor-positioning layout wrapper (`Anchored`).
//!
//! Designed for overlay popups, dropdowns,
//! menus, and tooltips declared inside [`Overlay`](matcha_better_tree::layer::Overlay):
//! during `layout`, it reads [`Context::anchor`] (recording `EnvMask::ANCHOR`), computes the
//! anchor's window-space AABB, optionally matches the anchor's width, flips across the
//! primary axis when the popup overflows the viewport edge and the opposite side has more
//! room, and clamps the result within the viewport margin.
//!
//! `AnchoredWidget` uses
//! [`HitPolicy::PASSTHROUGH`](matcha_better_tree::widget::HitPolicy::PASSTHROUGH) so pointer events
//! outside the child pass through. To dismiss on outside clicks, add a backdrop sibling in a [`Stack`].

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Extent, Measured, Position, Rect3};
use matcha_better_tree::widget::{
    Children, Dirty, LayoutEffect, MeasureChildren, TreeContext, View, Widget, WidgetInput,
    WidgetRender,
};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{
    measure_flexible_viewport, sanitize_bounds, sanitize_finite, sanitize_measured,
    sanitize_non_negative,
};

/// Preferred placement of an [`Anchored`] child relative to its anchor's window-space bounds.
///
/// The primary word (`Top`, `Bottom`, `Left`, `Right`) selects the side of the anchor; the
/// optional suffix (`Start`, `End`) selects cross-axis alignment (centered when omitted).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnchorPlacement {
    Top,
    TopStart,
    TopEnd,
    #[default]
    Bottom,
    BottomStart,
    BottomEnd,
    Left,
    LeftStart,
    LeftEnd,
    Right,
    RightStart,
    RightEnd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Top,
    Bottom,
    Left,
    Right,
}

impl Side {
    const fn opposite(self) -> Self {
        match self {
            Self::Top => Self::Bottom,
            Self::Bottom => Self::Top,
            Self::Left => Self::Right,
            Self::Right => Self::Left,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CrossAlignment {
    Start,
    Center,
    End,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PlacementAxes {
    side: Side,
    cross: CrossAlignment,
}

impl AnchorPlacement {
    const fn axes(self) -> PlacementAxes {
        match self {
            Self::Top => PlacementAxes {
                side: Side::Top,
                cross: CrossAlignment::Center,
            },
            Self::TopStart => PlacementAxes {
                side: Side::Top,
                cross: CrossAlignment::Start,
            },
            Self::TopEnd => PlacementAxes {
                side: Side::Top,
                cross: CrossAlignment::End,
            },
            Self::Bottom => PlacementAxes {
                side: Side::Bottom,
                cross: CrossAlignment::Center,
            },
            Self::BottomStart => PlacementAxes {
                side: Side::Bottom,
                cross: CrossAlignment::Start,
            },
            Self::BottomEnd => PlacementAxes {
                side: Side::Bottom,
                cross: CrossAlignment::End,
            },
            Self::Left => PlacementAxes {
                side: Side::Left,
                cross: CrossAlignment::Center,
            },
            Self::LeftStart => PlacementAxes {
                side: Side::Left,
                cross: CrossAlignment::Start,
            },
            Self::LeftEnd => PlacementAxes {
                side: Side::Left,
                cross: CrossAlignment::End,
            },
            Self::Right => PlacementAxes {
                side: Side::Right,
                cross: CrossAlignment::Center,
            },
            Self::RightStart => PlacementAxes {
                side: Side::Right,
                cross: CrossAlignment::Start,
            },
            Self::RightEnd => PlacementAxes {
                side: Side::Right,
                cross: CrossAlignment::End,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AnchoredConfig {
    pub placement: AnchorPlacement,
    area: Option<Rect3>,
    offset: f32,
    viewport_margin: f32,
    flip: bool,
    clamp: bool,
    pub match_anchor_width: bool,
}

impl AnchoredConfig {
    pub fn set_offset(&mut self, offset: f32) {
        self.offset = sanitize_finite(offset, 0.0);
    }

    pub fn set_viewport_margin(&mut self, margin: f32) {
        self.viewport_margin = sanitize_non_negative(margin);
    }
}

impl Default for AnchoredConfig {
    fn default() -> Self {
        Self {
            placement: AnchorPlacement::Bottom,
            area: None,
            offset: 0.0,
            viewport_margin: 0.0,
            flip: true,
            clamp: true,
            match_anchor_width: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct AnchorRect {
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
}

impl AnchorRect {
    fn from_position(pos: Position, area: Option<Rect3>, ctx: &mut Context) -> Option<Self> {
        let area = match area {
            Some(area) => area,
            None => {
                if !pos.bounds.x.is_finite() || !pos.bounds.y.is_finite() {
                    return None;
                }
                Rect3::xy([0.0; 2], [pos.bounds.x.max(0.0), pos.bounds.y.max(0.0)])
            }
        };
        let rect = ctx.project_anchor(area)?;
        let [min_x, min_y] = rect.position;
        Some(Self {
            min_x,
            min_y,
            max_x: min_x + rect.size[0],
            max_y: min_y + rect.size[1],
        })
    }

    fn width(self) -> f32 {
        self.max_x - self.min_x
    }

    fn center_x(self) -> f32 {
        0.5 * (self.min_x + self.max_x)
    }

    fn center_y(self) -> f32 {
        0.5 * (self.min_y + self.max_y)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Coords {
    x: f32,
    y: f32,
}

fn place_on_side(
    side: Side,
    cross: CrossAlignment,
    anchor: AnchorRect,
    child_w: f32,
    child_h: f32,
    offset: f32,
) -> Coords {
    match side {
        Side::Top => Coords {
            x: align_horizontal(cross, anchor, child_w),
            y: anchor.min_y - offset - child_h,
        },
        Side::Bottom => Coords {
            x: align_horizontal(cross, anchor, child_w),
            y: anchor.max_y + offset,
        },
        Side::Left => Coords {
            x: anchor.min_x - offset - child_w,
            y: align_vertical(cross, anchor, child_h),
        },
        Side::Right => Coords {
            x: anchor.max_x + offset,
            y: align_vertical(cross, anchor, child_h),
        },
    }
}

fn align_horizontal(cross: CrossAlignment, anchor: AnchorRect, child_w: f32) -> f32 {
    match cross {
        CrossAlignment::Start => anchor.min_x,
        CrossAlignment::Center => anchor.center_x() - 0.5 * child_w,
        CrossAlignment::End => anchor.max_x - child_w,
    }
}

fn align_vertical(cross: CrossAlignment, anchor: AnchorRect, child_h: f32) -> f32 {
    match cross {
        CrossAlignment::Start => anchor.min_y,
        CrossAlignment::Center => anchor.center_y() - 0.5 * child_h,
        CrossAlignment::End => anchor.max_y - child_h,
    }
}

fn available_room(side: Side, anchor: AnchorRect, viewport: Bounds, margin: f32, offset: f32) -> f32 {
    match side {
        Side::Top => (anchor.min_y - offset) - margin,
        Side::Bottom => (viewport.y - margin) - (anchor.max_y + offset),
        Side::Left => (anchor.min_x - offset) - margin,
        Side::Right => (viewport.x - margin) - (anchor.max_x + offset),
    }
}

fn overflows_primary_edge(
    side: Side,
    pos: Coords,
    child_w: f32,
    child_h: f32,
    viewport: Bounds,
    margin: f32,
) -> bool {
    match side {
        Side::Top => pos.y < margin,
        Side::Bottom => pos.y + child_h > viewport.y - margin,
        Side::Left => pos.x < margin,
        Side::Right => pos.x + child_w > viewport.x - margin,
    }
}

/// Positions a single child relative to [`Context::anchor`] with optional auto-flip,
/// viewport clamping, and anchor-width matching.
///
/// When [`Context::anchor`] is `None` or contains non-finite geometry, the child is
/// gracefully centered within this widget's layout bounds.
#[derive(Debug, Clone, PartialEq)]
pub struct Anchored<V: View> {
    config: AnchoredConfig,
    key: Option<u64>,
    label: Option<String>,
    child: V,
}

impl<V: View> Anchored<V> {
    pub(crate) fn parts(&self) -> (&AnchoredConfig, &V) {
        (&self.config, &self.child)
    }

    pub(crate) fn parts_mut(&mut self) -> (&mut AnchoredConfig, &mut V) {
        (&mut self.config, &mut self.child)
    }

    /// Creates an `Anchored` wrapper with default settings:
    /// `AnchorPlacement::Bottom`, `offset = 0.0`, `viewport_margin = 0.0`,
    /// `flip = true`, `clamp = true`, and `match_anchor_width = false`.
    #[must_use]
    pub fn new(child: V) -> Self {
        Self {
            config: AnchoredConfig::default(),
            key: None,
            label: None,
            child,
        }
    }

    /// Anchor to this region in the portal parent's local space. By default
    /// the anchor covers its entire local XY face.
    #[must_use]
    pub fn anchor_rect(mut self, area: Rect3) -> Self {
        self.config.area = Some(area);
        self
    }

    /// Sets the preferred placement relative to the anchor.
    #[must_use]
    pub fn placement(mut self, placement: AnchorPlacement) -> Self {
        self.config.placement = placement;
        self
    }

    /// Sets the gap along the primary placement axis in logical pixels (non-finite falls back to `0.0`).
    #[must_use]
    pub fn offset(mut self, offset: f32) -> Self {
        self.config.set_offset(offset);
        self
    }

    /// Sets the inset margin from the viewport edges in logical pixels (clamped to finite `>= 0.0`).
    #[must_use]
    pub fn viewport_margin(mut self, margin: f32) -> Self {
        self.config.set_viewport_margin(margin);
        self
    }

    /// Enables or disables flipping to the opposite side when the primary viewport edge overflows.
    #[must_use]
    pub fn flip(mut self, flip: bool) -> Self {
        self.config.flip = flip;
        self
    }

    /// Enables or disables clamping the placed child within the viewport bounds minus margin.
    #[must_use]
    pub fn clamp(mut self, clamp: bool) -> Self {
        self.config.clamp = clamp;
        self
    }

    /// When enabled, sets the child's minimum X constraint to the anchor's width (capped by available width).
    #[must_use]
    pub fn match_anchor_width(mut self, match_width: bool) -> Self {
        self.config.match_anchor_width = match_width;
        self
    }

    view_builders!(with_key, with_label);
}

impl<V: View> View for Anchored<V> {
    type W = AnchoredWidget<V>;
    type ChildData = ();

    view_metadata!();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let next = AnchoredWidget::<V> {
            config: self.config,
            _marker: std::marker::PhantomData,
        };
        let result = super::apply_settings(widget, next, |w| w.config);
        ctx.children(|children| children.child(&self.child));
        result
    }
}

pub struct AnchoredWidget<V: View> {
    config: AnchoredConfig,
    _marker: std::marker::PhantomData<fn() -> V>,
}

impl<V: View> Widget for AnchoredWidget<V> {
    type V = Anchored<V>;

    fn measure(
        &self,
        constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        measure_flexible_viewport(constraints)
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let viewport = sanitize_bounds(bounds);
        // Always read `ctx.anchor()` so `EnvMask::ANCHOR` is recorded in layout cache dependencies.
        let anchor_rect = ctx
            .anchor()
            .and_then(|pos| AnchorRect::from_position(pos, self.config.area, ctx));

        let margin = self.config.viewport_margin;
        let avail_w = (viewport.x - 2.0 * margin).max(0.0);
        let avail_h = (viewport.y - 2.0 * margin).max(0.0);

        let min_x = match anchor_rect {
            Some(rect) if self.config.match_anchor_width => rect.width().min(avail_w).max(0.0),
            _ => 0.0,
        };
        let child_constraints =
            Constraints::new([min_x, avail_w], [0.0, avail_h], [0.0, viewport.z]);

        let axes = self.config.placement.axes();
        let offset = self.config.offset;

        children.for_each(|_, mut child| {
            let raw = child.measure(child_constraints, ctx);
            let child_m = sanitize_measured(raw.min, raw.preferred, raw.max);
            let child_bounds = Bounds::new(
                child_m.preferred.x.max(min_x),
                child_m.preferred.y,
                child_m.preferred.z,
            );
            let child_w = child_bounds.x;
            let child_h = child_bounds.y;

            let mut pos = match anchor_rect {
                Some(anchor) => {
                    let mut side = axes.side;
                    let mut p = place_on_side(side, axes.cross, anchor, child_w, child_h, offset);
                    if self.config.flip
                        && overflows_primary_edge(side, p, child_w, child_h, viewport, margin)
                    {
                        let opposite = side.opposite();
                        let current_room = available_room(side, anchor, viewport, margin, offset);
                        let opposite_room =
                            available_room(opposite, anchor, viewport, margin, offset);
                        if opposite_room > current_room {
                            side = opposite;
                            p = place_on_side(side, axes.cross, anchor, child_w, child_h, offset);
                        }
                    }
                    p
                }
                None => Coords {
                    x: 0.5 * (viewport.x - child_w),
                    y: 0.5 * (viewport.y - child_h),
                },
            };

            if self.config.clamp {
                let max_x = (viewport.x - margin - child_w).max(margin);
                let max_y = (viewport.y - margin - child_h).max(margin);
                pos.x = pos.x.clamp(margin, max_x);
                pos.y = pos.y.clamp(margin, max_y);
            }

            child.layout(
                Position {
                    bounds: child_bounds,
                    affine: Matrix4::new_translation(&Vector3::new(pos.x, pos.y, 0.0)),
                },
                ctx,
            );
        });

        LayoutEffect::Unchanged
    }
}

impl<V: View> WidgetInput for AnchoredWidget<V> {}

impl<V: View> WidgetRender for AnchoredWidget<V> {
    fn paint_bounds(&self, _bounds: Bounds) -> Extent {
        Extent::Empty
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::probe_draw;
    use matcha_better_tree::widget::Draw;
    use matcha_better_tree::widget::{HitPolicy, InputPolicy};
    use std::sync::{Arc, Mutex};

    use matcha_better_tree::StandaloneUi;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::layer::Overlay;
    use matcha_better_tree::widget::{DeviceEvent, InputEffect, Propagation};
    use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
    use matcha_window::event::device_event::{
        DeviceEventData, DeviceEventState, ElementState, MouseInput,
    };

    #[derive(Default)]
    struct ProbeLog {
        measured_constraints: Vec<Constraints>,
        layout_bounds: Vec<Bounds>,
        hits: Vec<&'static str>,
    }

    #[derive(Clone)]
    struct PopupBox {
        size: Bounds,
        tag: &'static str,
        hit_policy: HitPolicy,
        log: Arc<Mutex<ProbeLog>>,
    }

    impl PopupBox {
        fn new(w: f32, h: f32, log: Arc<Mutex<ProbeLog>>) -> Self {
            Self {
                size: Bounds::xy(w, h),
                tag: "popup",
                hit_policy: HitPolicy::OPAQUE,
                log,
            }
        }

        fn with_tag(mut self, tag: &'static str) -> Self {
            self.tag = tag;
            self
        }
    }

    impl View for PopupBox {
        type W = Self;
        type ChildData = ();

        fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
            if let Some(mut widget) = widget {
                let changed = widget.size != self.size;
                widget.size = self.size;
                widget.tag = self.tag;
                widget.hit_policy = self.hit_policy;
                widget.log = Arc::clone(&self.log);
                let dirty = if changed {
                    Dirty::LAYOUT
                } else {
                    Dirty::empty()
                };
                (widget, dirty)
            } else {
                (Box::new(self.clone()), Dirty::empty())
            }
        }
    }

    impl Widget for PopupBox {
        type V = Self;

        fn measure(
            &self,
            constraints: Constraints,
            _children: MeasureChildren<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> Measured {
            self.log
                .lock()
                .expect("log lock")
                .measured_constraints
                .push(constraints);
            Measured::exact(self.size)
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            _children: Children<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            self.log
                .lock()
                .expect("log lock")
                .layout_bounds
                .push(bounds);
            LayoutEffect::Unchanged
        }
    }

    impl WidgetInput for PopupBox {
        fn input_policy(&self) -> InputPolicy {
            InputPolicy {
                hit: self.hit_policy,
                ..Default::default()
            }
        }

        fn input(
            &mut self,
            _bounds: Bounds,
            event: &DeviceEvent,
            _ctx: &mut Context<'_>,
        ) -> InputEffect {
            if matches!(
                event.event(),
                DeviceEventData::MouseInput {
                    event: Some(MouseInput::Click {
                        click_state: ElementState::Pressed(_),
                        ..
                    }),
                    ..
                }
            ) {
                self.log.lock().expect("log lock").hits.push(self.tag);
                return InputEffect {
                    propagation: Propagation::Stop,
                    ..InputEffect::default()
                };
            }
            InputEffect::default()
        }
    }

    impl WidgetRender for PopupBox {
        fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
            probe_draw(1)
        }
    }

    /// Places a single trigger child at an arbitrary `Position` (used as the anchor node).
    struct SceneWithOverlay<V: View> {
        anchor_pos: Position,
        trigger: TriggerWithOverlay<V>,
        backdrop_log: Option<Arc<Mutex<ProbeLog>>>,
    }

    struct TriggerWithOverlay<V: View> {
        overlay: Overlay<V>,
    }

    impl<V: View> View for TriggerWithOverlay<V> {
        type W = TriggerWithOverlayWidget<V>;
        type ChildData = ();

        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            ctx: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            let widget = widget.unwrap_or_else(|| {
                Box::new(TriggerWithOverlayWidget::<V>(std::marker::PhantomData))
            });
            ctx.children(|children| children.child(&self.overlay));
            (widget, Dirty::empty())
        }
    }

    struct TriggerWithOverlayWidget<V: View>(std::marker::PhantomData<fn() -> V>);

    impl<V: View> Widget for TriggerWithOverlayWidget<V> {
        type V = TriggerWithOverlay<V>;

        fn measure(
            &self,
            _constraints: Constraints,
            _children: MeasureChildren<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> Measured {
            Measured::default()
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

    impl<V: View> WidgetInput for TriggerWithOverlayWidget<V> {}

    impl<V: View> WidgetRender for TriggerWithOverlayWidget<V> {}

    impl<V: View> SceneWithOverlay<V> {
        fn new(anchor_pos: Position, content: V) -> Self {
            Self {
                anchor_pos,
                trigger: TriggerWithOverlay {
                    overlay: Overlay::new(content),
                },
                backdrop_log: None,
            }
        }

        fn with_backdrop(mut self, log: Arc<Mutex<ProbeLog>>) -> Self {
            self.backdrop_log = Some(log);
            self
        }
    }

    impl<V: View> View for SceneWithOverlay<V> {
        type W = SceneWithOverlayWidget<V>;
        type ChildData = ();

        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            ctx: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            let (widget, dirty) = if let Some(mut widget) = widget {
                let changed = widget.anchor_pos != self.anchor_pos;
                widget.anchor_pos = self.anchor_pos;
                widget.backdrop_log = self.backdrop_log.clone();
                let dirty = if changed {
                    Dirty::LAYOUT
                } else {
                    Dirty::empty()
                };
                (widget, dirty)
            } else {
                (
                    Box::new(SceneWithOverlayWidget::<V> {
                        anchor_pos: self.anchor_pos,
                        backdrop_log: self.backdrop_log.clone(),
                        _marker: std::marker::PhantomData,
                    }),
                    Dirty::empty(),
                )
            };
            ctx.children(|children| children.child(&self.trigger));
            (widget, dirty)
        }
    }

    struct SceneWithOverlayWidget<V: View> {
        anchor_pos: Position,
        backdrop_log: Option<Arc<Mutex<ProbeLog>>>,
        _marker: std::marker::PhantomData<fn() -> V>,
    }

    impl<V: View> Widget for SceneWithOverlayWidget<V> {
        type V = SceneWithOverlay<V>;

        fn measure(
            &self,
            _constraints: Constraints,
            _children: MeasureChildren<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> Measured {
            Measured::default()
        }

        fn layout(
            &mut self,
            _bounds: Bounds,
            mut children: Children<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            children.for_each(|_, mut child| {
                child.layout(self.anchor_pos, ctx);
            });
            LayoutEffect::Unchanged
        }
    }

    impl<V: View> WidgetInput for SceneWithOverlayWidget<V> {
        fn input_policy(&self) -> InputPolicy {
            InputPolicy {
                hit: if self.backdrop_log.is_some() {
                    HitPolicy::OPAQUE
                } else {
                    HitPolicy::PASSTHROUGH
                },
                ..Default::default()
            }
        }

        fn input(
            &mut self,
            _bounds: Bounds,
            event: &DeviceEvent,
            _ctx: &mut Context<'_>,
        ) -> InputEffect {
            if let Some(log) = &self.backdrop_log
                && matches!(
                    event.event(),
                    DeviceEventData::MouseInput {
                        event: Some(MouseInput::Click {
                            click_state: ElementState::Pressed(_),
                            ..
                        }),
                        ..
                    }
                )
            {
                log.lock().expect("log lock").hits.push("background");
                return InputEffect {
                    propagation: Propagation::Stop,
                    ..InputEffect::default()
                };
            }
            InputEffect::default()
        }
    }

    impl<V: View> WidgetRender for SceneWithOverlayWidget<V> {}

    fn anchor_at(x: f32, y: f32, w: f32, h: f32) -> Position {
        Position {
            bounds: Bounds::xy(w, h),
            affine: Matrix4::new_translation(&Vector3::new(x, y, 0.0)),
        }
    }

    fn run_anchored_scene(
        viewport: Bounds,
        anchor_pos: Position,
        anchored: Anchored<PopupBox>,
    ) -> [f32; 2] {
        let scene_view = SceneWithOverlay::new(anchor_pos, anchored);
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
        let mut ui = StandaloneUi::new();
        ui.update(&scene_view, env);
        let _ = ui.poll(env);
        ui.layout(viewport, env);
        let scene = ui.render(env).expect("render succeeds");
        let transform = scene.phases[0].objects[0].transform;
        [transform[(0, 3)], transform[(1, 3)]]
    }

    #[test]
    fn all_twelve_placements_position_child_correctly() {
        let viewport = Bounds::xy(800.0, 600.0);
        // Anchor rect: x in [300, 400] (w=100, cx=350), y in [250, 290] (h=40, cy=270)
        let anchor = anchor_at(300.0, 250.0, 100.0, 40.0);
        // Child size: 60 x 20
        let cases = [
            (AnchorPlacement::Top, [320.0, 230.0]),
            (AnchorPlacement::TopStart, [300.0, 230.0]),
            (AnchorPlacement::TopEnd, [340.0, 230.0]),
            (AnchorPlacement::Bottom, [320.0, 290.0]),
            (AnchorPlacement::BottomStart, [300.0, 290.0]),
            (AnchorPlacement::BottomEnd, [340.0, 290.0]),
            (AnchorPlacement::Left, [240.0, 260.0]),
            (AnchorPlacement::LeftStart, [240.0, 250.0]),
            (AnchorPlacement::LeftEnd, [240.0, 270.0]),
            (AnchorPlacement::Right, [400.0, 260.0]),
            (AnchorPlacement::RightStart, [400.0, 250.0]),
            (AnchorPlacement::RightEnd, [400.0, 270.0]),
        ];

        for (placement, expected) in cases {
            let log = Arc::new(Mutex::new(ProbeLog::default()));
            let pos = run_anchored_scene(
                viewport,
                anchor,
                Anchored::new(PopupBox::new(60.0, 20.0, log)).placement(placement),
            );
            assert_eq!(pos, expected, "placement {placement:?}");
        }
    }

    #[test]
    fn offset_applies_along_primary_axis_and_sanitizes_non_finite() {
        let viewport = Bounds::xy(800.0, 600.0);
        let anchor = anchor_at(300.0, 250.0, 100.0, 40.0);

        let log = Arc::new(Mutex::new(ProbeLog::default()));
        assert_eq!(
            run_anchored_scene(
                viewport,
                anchor,
                Anchored::new(PopupBox::new(60.0, 20.0, log))
                    .placement(AnchorPlacement::Bottom)
                    .offset(12.0),
            ),
            [320.0, 302.0]
        );

        let log = Arc::new(Mutex::new(ProbeLog::default()));
        assert_eq!(
            run_anchored_scene(
                viewport,
                anchor,
                Anchored::new(PopupBox::new(60.0, 20.0, log))
                    .placement(AnchorPlacement::Top)
                    .offset(12.0),
            ),
            [320.0, 218.0]
        );

        let log = Arc::new(Mutex::new(ProbeLog::default()));
        assert_eq!(
            run_anchored_scene(
                viewport,
                anchor,
                Anchored::new(PopupBox::new(60.0, 20.0, log))
                    .placement(AnchorPlacement::Left)
                    .offset(10.0),
            ),
            [230.0, 260.0]
        );

        let log = Arc::new(Mutex::new(ProbeLog::default()));
        assert_eq!(
            run_anchored_scene(
                viewport,
                anchor,
                Anchored::new(PopupBox::new(60.0, 20.0, log))
                    .placement(AnchorPlacement::Right)
                    .offset(10.0),
            ),
            [410.0, 260.0]
        );

        // Non-finite offset sanitizes to 0.0.
        let log = Arc::new(Mutex::new(ProbeLog::default()));
        assert_eq!(
            run_anchored_scene(
                viewport,
                anchor,
                Anchored::new(PopupBox::new(60.0, 20.0, log))
                    .placement(AnchorPlacement::Bottom)
                    .offset(f32::NAN),
            ),
            [320.0, 290.0]
        );
    }

    #[test]
    fn match_anchor_width_sets_min_x_and_clamps_to_available_width() {
        let viewport = Bounds::xy(400.0, 300.0);
        // Anchor width = 160, child natural width = 80, margin = 10 -> avail_w = 380.
        let log = Arc::new(Mutex::new(ProbeLog::default()));
        let anchor = anchor_at(100.0, 100.0, 160.0, 30.0);
        let pos = run_anchored_scene(
            viewport,
            anchor,
            Anchored::new(PopupBox::new(80.0, 40.0, Arc::clone(&log)))
                .placement(AnchorPlacement::BottomStart)
                .viewport_margin(10.0)
                .match_anchor_width(true),
        );
        {
            let guard = log.lock().expect("log lock");
            assert_eq!(
                guard.measured_constraints,
                vec![Constraints::new([160.0, 380.0], [0.0, 280.0], [0.0, 0.0])]
            );
            assert_eq!(guard.layout_bounds, vec![Bounds::xy(160.0, 40.0)]);
        }
        assert_eq!(pos, [100.0, 130.0]);

        // Anchor wider than available width (500 > avail_w 360) clamps min_x to 360.
        let log2 = Arc::new(Mutex::new(ProbeLog::default()));
        let wide_anchor = anchor_at(0.0, 100.0, 500.0, 30.0);
        let _ = run_anchored_scene(
            viewport,
            wide_anchor,
            Anchored::new(PopupBox::new(80.0, 40.0, Arc::clone(&log2)))
                .viewport_margin(20.0)
                .match_anchor_width(true),
        );
        let guard2 = log2.lock().expect("log lock");
        assert_eq!(
            guard2.measured_constraints,
            vec![Constraints::new([360.0, 360.0], [0.0, 260.0], [0.0, 0.0])]
        );
        assert_eq!(guard2.layout_bounds, vec![Bounds::xy(360.0, 40.0)]);
    }

    #[test]
    fn auto_flip_flips_on_overflow_across_all_four_edges() {
        let viewport = Bounds::xy(400.0, 300.0);

        // Near bottom edge -> BottomStart flips to TopStart.
        let log = Arc::new(Mutex::new(ProbeLog::default()));
        let pos = run_anchored_scene(
            viewport,
            anchor_at(100.0, 250.0, 80.0, 30.0),
            Anchored::new(PopupBox::new(80.0, 60.0, log))
                .placement(AnchorPlacement::BottomStart)
                .offset(4.0)
                .viewport_margin(8.0),
        );
        assert_eq!(pos, [100.0, 250.0 - 4.0 - 60.0]);

        // Near top edge -> TopEnd flips to BottomEnd.
        let log = Arc::new(Mutex::new(ProbeLog::default()));
        let pos = run_anchored_scene(
            viewport,
            anchor_at(100.0, 20.0, 80.0, 30.0),
            Anchored::new(PopupBox::new(60.0, 50.0, log))
                .placement(AnchorPlacement::TopEnd)
                .offset(4.0)
                .viewport_margin(8.0),
        );
        assert_eq!(pos, [120.0, 20.0 + 30.0 + 4.0]);

        // Near right edge -> RightStart flips to LeftStart.
        let log = Arc::new(Mutex::new(ProbeLog::default()));
        let pos = run_anchored_scene(
            viewport,
            anchor_at(340.0, 100.0, 40.0, 30.0),
            Anchored::new(PopupBox::new(80.0, 50.0, log))
                .placement(AnchorPlacement::RightStart)
                .offset(6.0)
                .viewport_margin(8.0),
        );
        assert_eq!(pos, [340.0 - 6.0 - 80.0, 100.0]);

        // Near left edge -> LeftEnd flips to RightEnd.
        let log = Arc::new(Mutex::new(ProbeLog::default()));
        let pos = run_anchored_scene(
            viewport,
            anchor_at(20.0, 100.0, 40.0, 30.0),
            Anchored::new(PopupBox::new(80.0, 50.0, log))
                .placement(AnchorPlacement::LeftEnd)
                .offset(6.0)
                .viewport_margin(8.0),
        );
        assert_eq!(pos, [20.0 + 40.0 + 6.0, 130.0 - 50.0]);

        // flip(false) prevents flipping even when overflowing (clamp keeps it in viewport).
        let log = Arc::new(Mutex::new(ProbeLog::default()));
        let pos = run_anchored_scene(
            viewport,
            anchor_at(100.0, 250.0, 80.0, 30.0),
            Anchored::new(PopupBox::new(80.0, 60.0, log))
                .placement(AnchorPlacement::BottomStart)
                .flip(false)
                .clamp(false),
        );
        assert_eq!(pos, [100.0, 280.0]);

        // Equal room on both sides does not flip (strictly more room required).
        let log = Arc::new(Mutex::new(ProbeLog::default()));
        let pos = run_anchored_scene(
            Bounds::xy(400.0, 200.0),
            anchor_at(100.0, 80.0, 80.0, 40.0), // room_top == 80, room_bottom == 80
            Anchored::new(PopupBox::new(80.0, 100.0, log))
                .placement(AnchorPlacement::BottomStart)
                .clamp(false),
        );
        assert_eq!(pos, [100.0, 120.0]);
    }

    #[test]
    fn clamp_and_viewport_margin_constrain_within_viewport() {
        let viewport = Bounds::xy(300.0, 200.0);

        // Cross-axis overflow left & right gets clamped to [margin, viewport - margin - child_w].
        let log = Arc::new(Mutex::new(ProbeLog::default()));
        let pos_left = run_anchored_scene(
            viewport,
            anchor_at(5.0, 50.0, 20.0, 20.0),
            Anchored::new(PopupBox::new(100.0, 40.0, log))
                .placement(AnchorPlacement::Bottom)
                .viewport_margin(12.0),
        );
        assert_eq!(pos_left, [12.0, 70.0]);

        let log = Arc::new(Mutex::new(ProbeLog::default()));
        let pos_right = run_anchored_scene(
            viewport,
            anchor_at(270.0, 50.0, 20.0, 20.0),
            Anchored::new(PopupBox::new(100.0, 40.0, log))
                .placement(AnchorPlacement::Bottom)
                .viewport_margin(12.0),
        );
        assert_eq!(pos_right, [300.0 - 12.0 - 100.0, 70.0]);

        // clamp(false) allows negative / overflowing coordinates.
        let log = Arc::new(Mutex::new(ProbeLog::default()));
        let pos_unclamped = run_anchored_scene(
            viewport,
            anchor_at(5.0, 50.0, 20.0, 20.0),
            Anchored::new(PopupBox::new(100.0, 40.0, log))
                .placement(AnchorPlacement::Bottom)
                .viewport_margin(12.0)
                .clamp(false),
        );
        // anchor center_x = 15, child_w = 100 -> x = -35.
        assert_eq!(pos_unclamped, [-35.0, 70.0]);

        // Negative / NaN viewport_margin sanitizes to 0.0.
        let log = Arc::new(Mutex::new(ProbeLog::default()));
        let pos_sanitized = run_anchored_scene(
            viewport,
            anchor_at(5.0, 50.0, 20.0, 20.0),
            Anchored::new(PopupBox::new(100.0, 40.0, log))
                .placement(AnchorPlacement::Bottom)
                .viewport_margin(-20.0),
        );
        assert_eq!(pos_sanitized, [0.0, 70.0]);
    }

    #[test]
    fn hit_policy_is_passthrough_so_clicks_outside_child_reach_background() {
        let log = Arc::new(Mutex::new(ProbeLog::default()));
        let viewport = Bounds::xy(400.0, 300.0);
        // Anchor at (100, 100, 80x20) -> BottomStart places 80x40 popup at (100, 120)..(180, 160).
        let anchored = Anchored::new(
            PopupBox::new(80.0, 40.0, Arc::clone(&log)).with_tag("popup"),
        )
        .placement(AnchorPlacement::BottomStart)
        .with_key(42)
        .with_label("menu-anchor");

        assert_eq!(View::key(&anchored), Some(42));
        assert_eq!(View::label(&anchored), Some("menu-anchor"));

        let check = anchored.clone();
        crate::test_support::with_tree_context(&mut StandaloneUi::new(), move |ctx| {
            let (widget, _) = check.apply(None, ctx);
            assert_eq!(widget.input_policy().hit, HitPolicy::PASSTHROUGH);
        });

        // End-to-end hit-testing: click inside popup hits popup; click outside passes through to background.
        let scene_view = SceneWithOverlay::new(anchor_at(100.0, 100.0, 80.0, 20.0), anchored)
            .with_backdrop(Arc::clone(&log));
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
        let mut ui = StandaloneUi::new();
        ui.update(&scene_view, env);
        let _ = ui.poll(env);
        ui.layout(viewport, env);

        let mut event_state = DeviceEventState::default();
        let mut click_at = |x: f32, y: f32| {
            let moved = event_state
                .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                    event: Some(MouseInput::Moved { position: [x, y] }),
                    dragging_from_primary: None,
                    dragging_from_secondary: None,
                    dragging_from_middle: None,
                }))
                .expect("moved event");
            let _ = ui.input(&moved, env);
            let pressed = event_state
                .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                    event: Some(MouseInput::ButtonInput {
                        state: ElementState::Pressed(0),
                        button: PhysicalMouseButton::Left,
                    }),
                    dragging_from_primary: None,
                    dragging_from_secondary: None,
                    dragging_from_middle: None,
                }))
                .expect("pressed event");
            let _ = ui.input(&pressed, env);
            let released = event_state
                .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                    event: Some(MouseInput::ButtonInput {
                        state: ElementState::Released(0),
                        button: PhysicalMouseButton::Left,
                    }),
                    dragging_from_primary: None,
                    dragging_from_secondary: None,
                    dragging_from_middle: None,
                }))
                .expect("released event");
            let _ = ui.input(&released, env);
        };

        click_at(140.0, 140.0);
        click_at(20.0, 20.0);

        assert_eq!(
            log.lock().expect("log lock").hits,
            vec!["popup", "background"]
        );
    }

    #[test]
    fn side_face_uses_the_anchors_local_z_axis() {
        let anchor = Position {
            bounds: Bounds::new(100., 40., 20.),
            affine: Matrix4::new_translation(&Vector3::new(200., 200., 0.))
                * Matrix4::from_axis_angle(&Vector3::y_axis(), std::f32::consts::FRAC_PI_2),
        };
        let area = Rect3 {
            origin: [0., 10., 5.],
            u: [0., 0., 15.],
            v: [0., 10., 0.],
        };
        let pos = run_anchored_scene(
            Bounds::xy(800., 600.),
            anchor,
            Anchored::new(PopupBox::new(40., 20., Arc::default()))
                .anchor_rect(area)
                .placement(AnchorPlacement::BottomStart),
        );
        assert_eq!(pos, [205., 220.]);
    }

    #[test]
    fn transformed_anchor_computes_window_space_aabb() {
        let viewport = Bounds::xy(800.0, 600.0);
        // 100x40 anchor translated to (200, 200) and rotated 90 degrees clockwise around its origin:
        // corners (0,0)->(200,200), (100,0)->(200,300), (0,40)->(160,200), (100,40)->(160,300).
        // Window-space AABB: x in [160, 200] (w=40), y in [200, 300] (h=100).
        let affine = Matrix4::new_translation(&Vector3::new(200.0, 200.0, 0.0))
            * Matrix4::from_axis_angle(&Vector3::z_axis(), std::f32::consts::FRAC_PI_2);
        let anchor = Position {
            bounds: Bounds::xy(100.0, 40.0),
            affine,
        };
        let log = Arc::new(Mutex::new(ProbeLog::default()));
        let pos = run_anchored_scene(
            viewport,
            anchor,
            Anchored::new(PopupBox::new(40.0, 20.0, log))
                .placement(AnchorPlacement::BottomStart)
                .offset(5.0),
        );
        assert!((pos[0] - 160.0).abs() < 1e-4, "expected x=160, got {}", pos[0]);
        assert!((pos[1] - 305.0).abs() < 1e-4, "expected y=305, got {}", pos[1]);
    }

    #[test]
    fn none_and_non_finite_anchor_fallback_centers_child_in_bounds() {
        let viewport = Bounds::xy(400.0, 300.0);
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);

        // Direct tree root without Overlay -> ctx.anchor() is None.
        let log = Arc::new(Mutex::new(ProbeLog::default()));
        let anchored = Anchored::new(PopupBox::new(100.0, 60.0, log))
            .placement(AnchorPlacement::BottomStart)
            .match_anchor_width(true);
        let mut ui = StandaloneUi::new();
        ui.update(&anchored, env);
        let _ = ui.poll(env);
        ui.layout(viewport, env);
        let scene = ui.render(env).expect("render succeeds");
        let t = scene.phases[0].objects[0].transform;
        assert_eq!([t[(0, 3)], t[(1, 3)]], [150.0, 120.0]);

        // Non-finite anchor transform -> gracefully centers child in bounds.
        let log_nf = Arc::new(Mutex::new(ProbeLog::default()));
        let bad_anchor = Position {
            bounds: Bounds::xy(80.0, 30.0),
            affine: Matrix4::new_translation(&Vector3::new(f32::NAN, 100.0, 0.0)),
        };
        let pos_nf = run_anchored_scene(
            viewport,
            bad_anchor,
            Anchored::new(PopupBox::new(100.0, 60.0, log_nf)),
        );
        assert_eq!(pos_nf, [150.0, 120.0]);
    }

    #[test]
    fn popup_projection_uses_render_depth_and_tracks_range_changes() {
        use matcha_better_tree::layer::Camera;
        let env = FrameEnv::default().with_viewport_size([200.; 2]);
        let viewport = Bounds::xy(200., 200.);
        let popup = Anchored::new(PopupBox::new(20., 10., Arc::default()))
            .placement(AnchorPlacement::BottomStart);
        let view = SceneWithOverlay::new(anchor_at(53., 20., 40., 40.), popup);
        let mut ui = StandaloneUi::new();
        ui.update(&view, env);
        let _ = ui.poll(env);
        // An invisible anchor uses the normal centered fallback.
        for (near, expected_x) in [(-1., 53.), (1., 90.)] {
            ui = ui.with_depth_range(near, 10.);
            ui.layout(viewport, env);
            let t = ui.render(env).unwrap().phases[0].objects[0].transform;
            assert_eq!(t[(0, 3)], expected_x);
        }
        ui = ui
            .with_camera(Camera::perspective_ui([200.; 2], 100.))
            .with_depth_range(1., 200.)
            .with_hit_test_depth_range(5000., 5000.01);
        ui.layout(viewport, env);
        let t = ui.render(env).unwrap().phases[0].objects[0].transform;
        assert!((t[(0, 3)] - 53.).abs() < 0.001, "{t}");
    }

    #[test]
    fn popup_tracks_perspective_camera_changes_in_an_orthographic_overlay() {
        use matcha_better_tree::layer::{Camera, DepthRange, Layer};
        let env = FrameEnv::default().with_viewport_size([200.; 2]);
        let mut anchor = anchor_at(0., 0., 40., 40.);
        anchor.affine[(2, 3)] = 100.;
        let popup = Anchored::new(PopupBox::new(20., 10., Arc::default()))
            .placement(AnchorPlacement::BottomStart);
        let view = SceneWithOverlay::new(anchor, popup);
        let mut ui = StandaloneUi::new()
            .with_depth_range(1., 500.)
            .with_layer_camera(
                Layer::Overlay,
                Camera::default(),
                DepthRange::new(-10., 10.),
            );
        ui.update(&view, env);
        let _ = ui.poll(env);
        for (distance, x, y) in [(100., 50., 70.), (300., 25., 55.)] {
            ui = ui.with_camera(Camera::perspective_ui([200.; 2], distance));
            ui.layout(Bounds::xy(200., 200.), env);
            let t = ui.render(env).unwrap().phases[0].objects[0].transform;
            assert!(
                (t[(0, 3)] - x).abs() < 0.001 && (t[(1, 3)] - y).abs() < 0.001,
                "{t}"
            );
        }
    }

    #[test]
    fn anchor_movement_invalidates_layout_and_repositions_child() {
        let viewport = Bounds::xy(800.0, 600.0);
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
        let log = Arc::new(Mutex::new(ProbeLog::default()));
        let anchored = Anchored::new(PopupBox::new(60.0, 20.0, log))
            .placement(AnchorPlacement::BottomStart);

        let mut ui = StandaloneUi::new();

        let view1 = SceneWithOverlay::new(anchor_at(100.0, 100.0, 80.0, 30.0), anchored.clone());
        ui.update(&view1, env);
        let _ = ui.poll(env);
        ui.layout(viewport, env);
        let scene1 = ui.render(env).expect("render 1");
        let t1 = scene1.phases[0].objects[0].transform;
        assert_eq!([t1[(0, 3)], t1[(1, 3)]], [100.0, 130.0]);

        let view2 = SceneWithOverlay::new(anchor_at(250.0, 200.0, 80.0, 30.0), anchored);
        ui.update(&view2, env);
        ui.layout(viewport, env);
        let scene2 = ui.render(env).expect("render 2");
        let t2 = scene2.phases[0].objects[0].transform;
        assert_eq!([t2[(0, 3)], t2[(1, 3)]], [250.0, 230.0]);
    }

    #[test]
    fn anchored_inside_stack_overlay_fills_viewport_without_inflating_unbounded() {
        use crate::layout::Stack;

        let viewport = Bounds::xy(400.0, 300.0);
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
        let log = Arc::new(Mutex::new(ProbeLog::default()));
        // Stack layering a popup inside Overlay relies on Anchored::measure() filling finite bounds.
        let stacked = Stack::new().child(
            Anchored::new(PopupBox::new(80.0, 60.0, log))
                .placement(AnchorPlacement::BottomStart)
                .viewport_margin(8.0),
        );
        // Anchor near bottom edge (y = 250..280) so it only flips if Stack gave Anchored full viewport height.
        let view = SceneWithOverlay::new(anchor_at(100.0, 250.0, 80.0, 30.0), stacked);
        let mut ui = StandaloneUi::new();
        ui.update(&view, env);
        let _ = ui.poll(env);
        ui.layout(viewport, env);
        let scene = ui.render(env).expect("render succeeds");
        let t = scene.phases[0].objects[0].transform;
        assert_eq!([t[(0, 3)], t[(1, 3)]], [100.0, 190.0]);
    }
}
