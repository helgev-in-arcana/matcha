//! Visual container and leaf view primitives (`Surface`, `Clip`, `Graphic`, and `ModelExt`).
//!
//! Keeping visual decoration, clipping, and standalone graphics orthogonal to layout
//! containers lets any [`View`] compose with any [`Visual`] without baking background,
//! border, or mask parameters into layout widgets. Retained `Widget` implementations
//! stay private behind [`View::build`] so callers work purely with declarative views.

use std::marker::PhantomData;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, Dirty, Draw, HitPolicy, LayoutEffect, MeasureChildren, MouseRay, View, Widget,
};
use nalgebra::Matrix4;

use super::resources::empty_clip_mask;
use super::shape::ShapeStyle;
use super::visual::{PaintSink, Visual};

/// Single-child view that paints a [`Visual`] behind its child, with optional visual
/// and pointer-hit clipping.
///
/// By default (`clip = false`), `Surface` is transparent to pointer hit-testing
/// ([`HitPolicy::PASSTHROUGH`]) and does not clip its child. Enabling [`Self::clip`]
/// attaches `visual.clip_mask(bounds, ctx)` as `Draw::mask` and switches hit-testing
/// to [`HitPolicy::CLIP_PASSTHROUGH`] unless opted out via [`Self::clip_hit_test`].
#[derive(Debug, Clone, PartialEq)]
pub struct Surface<V: View, M: Visual> {
    child: V,
    visual: M,
    clip: bool,
    clip_hit_test: bool,
    key: Option<u64>,
    label: Option<String>,
}

impl<V: View, M: Visual> Surface<V, M> {
    /// Creates a `Surface` painting `visual` behind `child`.
    ///
    /// Defaults to unclipped (`clip = false`, `clip_hit_test = true`).
    #[must_use]
    pub fn new(child: V, visual: M) -> Self {
        Self {
            child,
            visual,
            clip: false,
            clip_hit_test: true,
            key: None,
            label: None,
        }
    }

    /// Controls whether the child subtree is visually clipped to the visual's clip mask.
    #[must_use]
    pub fn clip(mut self, clip: bool) -> Self {
        self.clip = clip;
        self
    }

    /// Controls whether pointer hit-testing is clipped to the visual's shape when
    /// [`Self::clip`] is enabled.
    ///
    /// Has no effect when `clip` is `false`.
    #[must_use]
    pub fn clip_hit_test(mut self, clip_hit_test: bool) -> Self {
        self.clip_hit_test = clip_hit_test;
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

impl<V: View, M: Visual> View for Surface<V, M> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        SurfaceWidget::<V, M> {
            visual: self.visual.clone(),
            clip: self.clip,
            clip_hit_test: self.clip_hit_test,
            _marker: PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.child);
    }
}

struct SurfaceWidget<V: View, M: Visual> {
    visual: M,
    clip: bool,
    clip_hit_test: bool,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View, M: Visual> Widget for SurfaceWidget<V, M> {
    type V = Surface<V, M>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        if self.visual != view.visual
            || self.clip != view.clip
            || self.clip_hit_test != view.clip_hit_test
        {
            self.visual = view.visual.clone();
            self.clip = view.clip;
            self.clip_hit_test = view.clip_hit_test;
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }

    fn hit_policy(&self) -> HitPolicy {
        if self.clip && self.clip_hit_test {
            HitPolicy::CLIP_PASSTHROUGH
        } else {
            HitPolicy::PASSTHROUGH
        }
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> bool {
        self.visual.hit_test(bounds, ray, ctx)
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
        let mut draw = Draw::default();
        self.visual.paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        if self.clip {
            draw.mask = Some(
                self.visual
                    .clip_mask(bounds, ctx)
                    .unwrap_or_else(empty_clip_mask),
            );
        }
        draw
    }
}

/// Single-child view that applies only a [`Visual::clip_mask`] to its descendant subtree
/// without painting any fill or border of its own.
#[derive(Debug, Clone, PartialEq)]
pub struct Clip<V: View, M: Visual> {
    child: V,
    mask: M,
    clip_hit_test: bool,
    key: Option<u64>,
    label: Option<String>,
}

impl<V: View, M: Visual> Clip<V, M> {
    /// Creates a `Clip` wrapper using `mask`'s clip mask and hit-test shape.
    ///
    /// Pointer hit-test clipping is enabled by default (`clip_hit_test = true`).
    #[must_use]
    pub fn new(child: V, mask: M) -> Self {
        Self {
            child,
            mask,
            clip_hit_test: true,
            key: None,
            label: None,
        }
    }

    /// Controls whether pointer hit-testing is clipped to the mask shape.
    #[must_use]
    pub fn clip_hit_test(mut self, clip_hit_test: bool) -> Self {
        self.clip_hit_test = clip_hit_test;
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

impl<V: View> Clip<V, ShapeStyle> {
    /// Clips `child` to its axis-aligned bounding rectangle.
    #[must_use]
    pub fn rect(child: V) -> Self {
        Self::new(child, ShapeStyle::rect())
    }

    /// Clips `child` to a rounded rectangle with uniform corner `radius`.
    #[must_use]
    pub fn rounded(child: V, radius: f32) -> Self {
        Self::new(child, ShapeStyle::rounded(radius))
    }
}

impl<V: View, M: Visual> View for Clip<V, M> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        ClipWidget::<V, M> {
            mask: self.mask.clone(),
            clip_hit_test: self.clip_hit_test,
            _marker: PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.child);
    }
}

struct ClipWidget<V: View, M: Visual> {
    mask: M,
    clip_hit_test: bool,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View, M: Visual> Widget for ClipWidget<V, M> {
    type V = Clip<V, M>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        if self.mask != view.mask || self.clip_hit_test != view.clip_hit_test {
            self.mask = view.mask.clone();
            self.clip_hit_test = view.clip_hit_test;
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }

    fn hit_policy(&self) -> HitPolicy {
        if self.clip_hit_test {
            HitPolicy::CLIP_PASSTHROUGH
        } else {
            HitPolicy::PASSTHROUGH
        }
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> bool {
        self.mask.hit_test(bounds, ray, ctx)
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
        Draw {
            color: Default::default(),
            mask: Some(
                self.mask
                    .clip_mask(bounds, ctx)
                    .unwrap_or_else(empty_clip_mask),
            ),
        }
    }
}

/// Zero-child leaf view that paints a standalone [`Visual`] into its assigned bounds.
///
/// Reports a flexible size range from `0` up to [`Constraints::UNBOUNDED`] on X/Y
/// (and `0` on Z), so its parent or an explicit sizing wrapper determines its extent.
#[derive(Debug, Clone, PartialEq)]
pub struct Graphic<M: Visual> {
    visual: M,
    key: Option<u64>,
    label: Option<String>,
}

impl<M: Visual> Graphic<M> {
    /// Creates a standalone `Graphic` view backed by `visual`.
    #[must_use]
    pub fn new(visual: M) -> Self {
        Self {
            visual,
            key: None,
            label: None,
        }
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

impl<M: Visual> View for Graphic<M> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        GraphicWidget {
            visual: self.visual.clone(),
        }
    }
}

struct GraphicWidget<M: Visual> {
    visual: M,
}

impl<M: Visual> Widget for GraphicWidget<M> {
    type V = Graphic<M>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        if self.visual != view.visual {
            self.visual = view.visual.clone();
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::PASSTHROUGH
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> bool {
        self.visual.hit_test(bounds, ray, ctx)
    }

    fn measure(
        &self,
        _constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        Measured::new(
            Bounds::xy(0.0, 0.0),
            Bounds::xy(0.0, 0.0),
            Bounds::new(Constraints::UNBOUNDED, Constraints::UNBOUNDED, 0.0),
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
        self.visual.paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        draw
    }
}

/// Ergonomic postfix builders for decorating any [`View`] with [`Surface`] or [`Clip`].
///
/// Postfix combinators wrap **inside-out**: each chained call becomes the parent of the
/// previous view. To avoid colliding with [`Surface::clip(bool)`](Surface::clip), clip
/// combinators are named [`Self::clip_with`], [`Self::clip_rect`], and [`Self::clip_rounded`].
pub trait ModelExt: View + Sized {
    /// Wraps `self` in a [`Surface`] that paints `visual` behind it.
    #[must_use]
    fn surface<M: Visual>(self, visual: M) -> Surface<Self, M> {
        Surface::new(self, visual)
    }

    /// Wraps `self` in a [`Clip`] that masks `self` and its descendants using `mask`.
    #[must_use]
    fn clip_with<M: Visual>(self, mask: M) -> Clip<Self, M> {
        Clip::new(self, mask)
    }

    /// Wraps `self` in a [`Clip`] that masks `self` and its descendants to its bounding rectangle.
    #[must_use]
    fn clip_rect(self) -> Clip<Self, ShapeStyle> {
        Clip::rect(self)
    }

    /// Wraps `self` in a [`Clip`] that masks `self` and its descendants to a rounded rectangle
    /// with uniform corner `radius`.
    #[must_use]
    fn clip_rounded(self, radius: f32) -> Clip<Self, ShapeStyle> {
        Clip::rounded(self, radius)
    }
}

impl<V: View + Sized> ModelExt for V {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::color::Color;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::pass::{input, layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::widget::{DeviceEvent, InputEffect, Paint, Propagation};
    use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
    use matcha_window::event::device_event::{
        DeviceEventData, DeviceEventState, ElementState, MouseInput,
    };
    use render_interface::{MeshDescriptor, MeshSource, TextureDescriptor, TextureSource};
    use std::rc::Rc;
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    #[derive(Default)]
    struct ProbeState {
        measured_constraints: Vec<Constraints>,
        layout_bounds: Vec<Bounds>,
        parent_measured: Vec<Measured>,
        clicks: usize,
    }

    #[derive(Clone)]
    struct ProbeLeaf {
        reported: Measured,
        opaque_hit: bool,
        emit_paint: bool,
        state: Arc<Mutex<ProbeState>>,
    }

    impl View for ProbeLeaf {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            self.clone()
        }
    }

    impl Widget for ProbeLeaf {
        type V = Self;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            self.reported = view.reported;
            self.opaque_hit = view.opaque_hit;
            self.emit_paint = view.emit_paint;
            self.state = Arc::clone(&view.state);
            Dirty::empty()
        }

        fn hit_policy(&self) -> HitPolicy {
            if self.opaque_hit {
                HitPolicy::OPAQUE
            } else {
                HitPolicy::PASSTHROUGH
            }
        }

        fn input(
            &mut self,
            _bounds: Bounds,
            event: &DeviceEvent,
            _ctx: &mut Context<'_>,
        ) -> InputEffect {
            if event.on_click(|_| ()).is_some() {
                self.state.lock().expect("probe lock").clicks += 1;
                return InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture: Default::default(),
                };
            }
            InputEffect::default()
        }

        fn measure(
            &self,
            constraints: Constraints,
            _: MeasureChildren<'_, ()>,
            _: &mut Context<'_>,
        ) -> Measured {
            self.state
                .lock()
                .expect("probe lock")
                .measured_constraints
                .push(constraints);
            self.reported
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            _: Children<'_, ()>,
            _: &mut Context<'_>,
        ) -> LayoutEffect {
            self.state
                .lock()
                .expect("probe lock")
                .layout_bounds
                .push(bounds);
            LayoutEffect::Unchanged
        }

        fn render(&self, _: Bounds, _: &mut Context<'_>) -> Draw {
            let mut draw = Draw::default();
            if self.emit_paint {
                draw.color.push(Paint {
                    mesh: MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(())),
                    texture: TextureSource::new(
                        TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8Unorm),
                        |_| Ok(()),
                    ),
                    transform: Matrix4::identity(),
                    opacity: 1.0,
                    mask: None,
                    reads_backdrop: false,
                });
            }
            draw
        }
    }

    struct MeasureDriver<V: View> {
        constraints: Constraints,
        state: Arc<Mutex<ProbeState>>,
        child: V,
    }

    impl<V: View> View for MeasureDriver<V> {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            MeasureDriverWidget::<V> {
                constraints: self.constraints,
                state: Arc::clone(&self.state),
                _marker: PhantomData,
            }
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            children.child(&self.child);
        }
    }

    struct MeasureDriverWidget<V: View> {
        constraints: Constraints,
        state: Arc<Mutex<ProbeState>>,
        _marker: PhantomData<fn() -> V>,
    }

    impl<V: View> Widget for MeasureDriverWidget<V> {
        type V = MeasureDriver<V>;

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
                self.state
                    .lock()
                    .expect("probe lock")
                    .parent_measured
                    .push(m);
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

    #[derive(Clone)]
    struct CountingVisual {
        tag: u32,
        paints: Arc<AtomicUsize>,
    }

    impl PartialEq for CountingVisual {
        fn eq(&self, other: &Self) -> bool {
            self.tag == other.tag
        }
    }

    impl Visual for CountingVisual {
        fn paint(&self, _bounds: Bounds, _ctx: &mut Context<'_>, _sink: &mut PaintSink<'_>) {
            self.paints.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn dispatch_click(
        tree: &mut Tree,
        position: [f32; 2],
        env: FrameEnv,
        services: &mut Services,
    ) {
        let mut device = DeviceEventState::default();
        let moved = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position }),
            }))
            .expect("move event");
        let _ = input::input(tree, &moved, env, services);

        let pressed = device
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
        let _ = input::input(tree, &pressed, env, services);

        let released = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Released(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("release event");
        let _ = input::input(tree, &released, env, services);
    }

    #[test]
    fn surface_passes_through_measure_and_layout_preserving_z() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let child_m = Measured::new(
            Bounds::new(10.0, 20.0, 1.0),
            Bounds::new(30.0, 40.0, 2.0),
            Bounds::new(50.0, Constraints::UNBOUNDED, 3.0),
        );
        let surf = ProbeLeaf {
            reported: child_m,
            opaque_hit: false,
            emit_paint: true,
            state: Arc::clone(&state),
        }
        .surface(ShapeStyle::rect().fill(Color::WHITE))
        .key(42)
        .label("bg-surface");

        assert_eq!(View::key(&surf), Some(42));
        assert_eq!(View::label(&surf), Some("bg-surface"));

        let constraints = Constraints::new([5.0, 100.0], [10.0, Constraints::UNBOUNDED], [1.0, 9.0]);
        let driver = MeasureDriver {
            constraints,
            state: Arc::clone(&state),
            child: surf,
        };

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&driver, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::new(80.0, 60.0, 5.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");

        let guard = state.lock().expect("probe lock");
        assert_eq!(guard.measured_constraints, vec![constraints]);
        assert_eq!(guard.parent_measured, vec![child_m]);
        assert_eq!(guard.layout_bounds, vec![Bounds::new(80.0, 60.0, 5.0)]);
        // Surface paints its rect fill before the child's paint; unclipped -> no masks.
        assert_eq!(scene.phases[0].objects.len(), 2);
        assert!(scene.pixel_masks.is_empty());
    }

    #[test]
    fn surface_clip_and_clip_hit_test_control_mask_and_pointer_pruning() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let leaf = ProbeLeaf {
            reported: Measured::exact(Bounds::xy(100.0, 100.0)),
            opaque_hit: true,
            emit_paint: true,
            state: Arc::clone(&state),
        };
        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();

        // Clipped circle surface: corner (2, 2) is outside inscribed circle, center (50, 50) inside.
        let clipped = Surface::new(leaf.clone(), ShapeStyle::circle().fill(Color::WHITE)).clip(true);
        tree.update(&clipped, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");
        assert_eq!(scene.pixel_masks.len(), 1);

        dispatch_click(&mut tree, [2.0, 2.0], env, &mut services);
        assert_eq!(state.lock().expect("lock").clicks, 0);
        dispatch_click(&mut tree, [50.0, 50.0], env, &mut services);
        assert_eq!(state.lock().expect("lock").clicks, 1);

        // Opting out of clip_hit_test keeps the visual mask while delivering corner clicks.
        let visual_only = clipped.clip_hit_test(false);
        tree.update(&visual_only, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");
        assert_eq!(scene.pixel_masks.len(), 1);

        dispatch_click(&mut tree, [2.0, 2.0], env, &mut services);
        assert_eq!(state.lock().expect("lock").clicks, 2);
    }

    #[test]
    fn surface_update_only_rerenders_when_properties_change() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let leaf = ProbeLeaf {
            reported: Measured::exact(Bounds::xy(40.0, 40.0)),
            opaque_hit: false,
            emit_paint: false,
            state,
        };
        let paints = Arc::new(AtomicUsize::new(0));
        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();

        let v1 = Surface::new(
            leaf.clone(),
            CountingVisual {
                tag: 1,
                paints: Arc::clone(&paints),
            },
        );
        tree.update(&v1, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(40.0, 40.0), env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("render 1");
        assert_eq!(paints.load(Ordering::Relaxed), 1);

        // Unchanged visual/clip/clip_hit_test reuses cached draw.
        tree.update(&v1, env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("render 2");
        assert_eq!(paints.load(Ordering::Relaxed), 1);

        // Changing tag invalidates render.
        let v2 = Surface::new(
            leaf,
            CountingVisual {
                tag: 2,
                paints: Arc::clone(&paints),
            },
        );
        tree.update(&v2, env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("render 3");
        assert_eq!(paints.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn clip_emits_only_mask_and_respects_clip_hit_test() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let leaf = ProbeLeaf {
            reported: Measured::exact(Bounds::xy(100.0, 100.0)),
            opaque_hit: true,
            emit_paint: true,
            state: Arc::clone(&state),
        };
        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();

        let rounded = Clip::rounded(leaf.clone(), 40.0).key(7).label("rounded-clip");
        assert_eq!(View::key(&rounded), Some(7));
        assert_eq!(View::label(&rounded), Some("rounded-clip"));

        tree.update(&rounded, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");
        // Clip itself emits zero color objects; only the child's paint appears, masked.
        assert_eq!(scene.phases[0].objects.len(), 1);
        assert_eq!(scene.pixel_masks.len(), 1);
        assert!(scene.phases[0].objects[0].mask.is_some());

        // Corner (2, 2) is pruned by the rounded corner radius of 40.
        dispatch_click(&mut tree, [2.0, 2.0], env, &mut services);
        assert_eq!(state.lock().expect("lock").clicks, 0);
        dispatch_click(&mut tree, [50.0, 50.0], env, &mut services);
        assert_eq!(state.lock().expect("lock").clicks, 1);

        // ModelExt clip combinators and Clip::rect work cleanly without colliding with Surface::clip.
        let rect_clip = Clip::rect(leaf.clone()).clip_hit_test(false);
        tree.update(&rect_clip, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");
        assert_eq!(scene.pixel_masks.len(), 1);

        let via_clip_with = leaf.clone().clip_with(ShapeStyle::circle());
        assert_eq!(View::key(&via_clip_with), None);
        let via_clip_rect = leaf.clone().clip_rect();
        assert_eq!(via_clip_rect.mask, ShapeStyle::rect());
        let via_clip_rounded = leaf.clone().clip_rounded(12.0);
        assert_eq!(via_clip_rounded.mask, ShapeStyle::rounded(12.0));
        let surface_clipped = leaf.surface(ShapeStyle::rect()).clip(true);
        assert!(surface_clipped.clip);
    }

    #[test]
    fn graphic_measures_flexible_zero_to_unbounded_and_paints_visual() {
        let state = Arc::new(Mutex::new(ProbeState::default()));
        let graphic = Graphic::new(ShapeStyle::rect().fill(Color::BLACK))
            .key(11)
            .label("swatch");
        assert_eq!(View::key(&graphic), Some(11));
        assert_eq!(View::label(&graphic), Some("swatch"));

        let driver = MeasureDriver {
            constraints: Constraints::from_max_size([200.0, 120.0]),
            state: Arc::clone(&state),
            child: graphic,
        };

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&driver, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(50.0, 30.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");

        let expected_m = Measured::new(
            Bounds::xy(0.0, 0.0),
            Bounds::xy(0.0, 0.0),
            Bounds::new(Constraints::UNBOUNDED, Constraints::UNBOUNDED, 0.0),
        );
        assert_eq!(state.lock().expect("lock").parent_measured, vec![expected_m]);
        assert_eq!(scene.phases[0].objects.len(), 1);

        // Zero bounds emits no objects.
        layout::layout(&mut tree, Bounds::xy(0.0, 30.0), env, &mut services);
        let empty_scene = render::render(&mut tree, env, &mut services).expect("render succeeds");
        assert!(empty_scene.phases[0].objects.is_empty());
    }

    #[test]
    fn wrapper_widgets_remain_send_and_sync_even_for_non_send_view() {
        struct LocalView(#[allow(dead_code)] Rc<()>);

        impl View for LocalView {
            type ChildData = ();

            fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
                LocalWidget
            }
        }

        struct LocalWidget;

        impl Widget for LocalWidget {
            type V = LocalView;

            fn update(&mut self, _: &Self::V, _: &mut Context<'_>) -> Dirty {
                Dirty::empty()
            }

            fn measure(
                &self,
                _: Constraints,
                _: MeasureChildren<'_, ()>,
                _: &mut Context<'_>,
            ) -> Measured {
                Measured::default()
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

        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<SurfaceWidget<LocalView, ShapeStyle>>();
        assert_send_sync::<ClipWidget<LocalView, ShapeStyle>>();
        assert_send_sync::<GraphicWidget<ShapeStyle>>();
    }
}
