//! Keyboard and focus interaction wrapper ([`KeyArea`] and [`KeyState`]).
//!
//! `KeyArea` attaches focus participation, preview (capture-phase) and bubble-phase
//! keyboard handlers, modifier tracking, and focus-change notifications to any child
//! [`View`]. It defaults to headless (emitting no visual chrome) and optionally accepts
//! a state-driven [`KeyArea::visual`] resolver and [`KeyArea::clip`] flag without
//! affecting measurement or layout.
//!
//! Returning [`Propagation::Continue`] from `on_key_down` cooperates cleanly with the
//! framework's built-in `Tab` / `Shift+Tab` focus traversal; returning
//! [`Propagation::Stop`] consumes the key and suppresses default traversal.

use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, DeviceEvent, Dirty, Draw, FocusPolicy, FocusReason, HitPolicy, InputEffect,
    LayoutEffect, MeasureChildren, MouseRay, PointerCapture, Presence, Propagation, View, Widget,
    WidgetEvent,
};
use matcha_window::event::device_event::{DeviceEventData, ElementState, KeyInput, Modifiers};
use nalgebra::Matrix4;

use crate::model::{EmptyVisual, ShapeStyle, Visual};

use super::visual_slot::{VisualResolver, VisualSlot};
use super::{FocusChange, SharedCallback};

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
type KeyCallback = Arc<dyn Fn(&KeyInput) -> Propagation + Send + Sync + 'static>;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
type KeyCallback = Arc<dyn Fn(&KeyInput) -> Propagation + 'static>;

type ModifiersCallback = SharedCallback<Modifiers>;
type FocusCallback = SharedCallback<FocusChange>;

/// Interaction state snapshot passed to a [`KeyArea`] visual resolver.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct KeyState {
    /// Whether this `KeyArea` or any of its descendants currently holds keyboard focus.
    pub focused: bool,
    /// Whether focus is within this `KeyArea` and originated from keyboard navigation.
    pub focus_visible: bool,
    /// Whether keyboard handling and focus participation are disabled.
    pub disabled: bool,
}

/// Single-child [`View`] handling keyboard events, modifiers, focus state, and optional
/// state-driven visual presentation.
#[derive(Clone)]
pub struct KeyArea<V: View, R: Visual = EmptyVisual> {
    child: V,
    focus_policy: FocusPolicy,
    hit_policy: HitPolicy,
    disabled: bool,
    auto_focus: bool,
    visual: Option<VisualResolver<KeyState, R>>,
    clip: bool,
    on_preview_key_down: Option<KeyCallback>,
    on_key_down: Option<KeyCallback>,
    on_key_up: Option<KeyCallback>,
    on_modifiers_change: Option<ModifiersCallback>,
    on_focus_change: Option<FocusCallback>,
    key: Option<u64>,
    label: Option<String>,
}

impl<V: View + fmt::Debug, R: Visual> fmt::Debug for KeyArea<V, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KeyArea")
            .field("child", &self.child)
            .field("focus_policy", &self.focus_policy)
            .field("hit_policy", &self.hit_policy)
            .field("disabled", &self.disabled)
            .field("auto_focus", &self.auto_focus)
            .field("has_visual", &self.visual.is_some())
            .field("clip", &self.clip)
            .field("has_on_preview_key_down", &self.on_preview_key_down.is_some())
            .field("has_on_key_down", &self.on_key_down.is_some())
            .field("has_on_key_up", &self.on_key_up.is_some())
            .field("has_on_modifiers_change", &self.on_modifiers_change.is_some())
            .field("has_on_focus_change", &self.on_focus_change.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish()
    }
}

impl<V: View> KeyArea<V, EmptyVisual> {
    /// Creates a `KeyArea` wrapping `child`.
    ///
    /// Defaults to [`FocusPolicy::Focusable`], [`HitPolicy::OPAQUE`], enabled (`disabled = false`),
    /// `auto_focus = false`, headless (no visual), and unclipped (`clip = false`).
    #[must_use]
    pub fn new(child: V) -> Self {
        Self {
            child,
            focus_policy: FocusPolicy::Focusable,
            hit_policy: HitPolicy::OPAQUE,
            disabled: false,
            auto_focus: false,
            visual: None,
            clip: false,
            on_preview_key_down: None,
            on_key_down: None,
            on_key_up: None,
            on_modifiers_change: None,
            on_focus_change: None,
            key: None,
            label: None,
        }
    }
}

impl<V: View, R: Visual> KeyArea<V, R> {
    /// Sets the [`FocusPolicy`] reported while this `KeyArea` is enabled.
    #[must_use]
    pub fn focus_policy(mut self, policy: FocusPolicy) -> Self {
        self.focus_policy = policy;
        self
    }

    /// Sets the [`HitPolicy`] used for pointer hit-testing (e.g. click-to-focus).
    #[must_use]
    pub fn hit_policy(mut self, policy: HitPolicy) -> Self {
        self.hit_policy = policy;
        self
    }

    /// Disables keyboard handling and focus participation (`FocusPolicy::None`) when `true`.
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    /// Requests keyboard focus when this widget is first built (ignored if disabled or
    /// unfocusable via [`FocusPolicy::None`]).
    #[must_use]
    pub fn auto_focus(mut self, auto_focus: bool) -> Self {
        self.auto_focus = auto_focus;
        self
    }

    /// Attaches a state-driven [`Visual`] resolver painted behind `child`.
    ///
    /// The resolver is evaluated on build, view updates, and [`KeyState`] transitions.
    /// Re-rendering is triggered only when the resolved visual compares unequal to the
    /// previously painted one.
    #[must_use]
    pub fn visual<R2: Visual>(
        self,
        resolver: impl Fn(KeyState) -> R2 + utils::MaybeSendSync + 'static,
    ) -> KeyArea<V, R2> {
        KeyArea {
            child: self.child,
            focus_policy: self.focus_policy,
            hit_policy: self.hit_policy,
            disabled: self.disabled,
            auto_focus: self.auto_focus,
            visual: Some(Arc::new(resolver)),
            clip: self.clip,
            on_preview_key_down: self.on_preview_key_down,
            on_key_down: self.on_key_down,
            on_key_up: self.on_key_up,
            on_modifiers_change: self.on_modifiers_change,
            on_focus_change: self.on_focus_change,
            key: self.key,
            label: self.label,
        }
    }

    /// Controls whether the child subtree and pointer hit-testing are clipped to the visual's
    /// shape (or the bounding rectangle when no visual is attached).
    #[must_use]
    pub fn clip(mut self, clip: bool) -> Self {
        self.clip = clip;
        self
    }

    /// Registers a capture-phase (root-to-target) key-down interceptor.
    #[must_use]
    pub fn on_preview_key_down(
        mut self,
        callback: impl Fn(&KeyInput) -> Propagation + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_preview_key_down = Some(Arc::new(callback));
        self
    }

    /// Registers a bubble-phase (target-to-root) key-down handler.
    #[must_use]
    pub fn on_key_down(
        mut self,
        callback: impl Fn(&KeyInput) -> Propagation + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_key_down = Some(Arc::new(callback));
        self
    }

    /// Registers a bubble-phase (target-to-root) key-up handler.
    #[must_use]
    pub fn on_key_up(
        mut self,
        callback: impl Fn(&KeyInput) -> Propagation + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_key_up = Some(Arc::new(callback));
        self
    }

    /// Registers a callback invoked when keyboard modifier flags change.
    #[must_use]
    pub fn on_modifiers_change(
        mut self,
        callback: impl Fn(Modifiers) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_modifiers_change = Some(Arc::new(callback));
        self
    }

    /// Registers a callback invoked whenever this widget's focus presence changes.
    #[must_use]
    pub fn on_focus_change(
        mut self,
        callback: impl Fn(FocusChange) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_focus_change = Some(Arc::new(callback));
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

impl<V: View, R: Visual> View for KeyArea<V, R> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        if self.auto_focus && !self.disabled && self.focus_policy.is_focusable() {
            ctx.context().request_focus();
        }
        let initial_state = KeyState {
            focused: false,
            focus_visible: false,
            disabled: self.disabled,
        };
        KeyAreaWidget::<V, R> {
            focus_policy: self.focus_policy,
            hit_policy: self.hit_policy,
            disabled: self.disabled,
            clip: self.clip,
            focus_presence: Presence::None,
            focus_reason: None,
            visual: VisualSlot::build(self.visual.clone(), initial_state),
            on_preview_key_down: self.on_preview_key_down.clone(),
            on_key_down: self.on_key_down.clone(),
            on_key_up: self.on_key_up.clone(),
            on_modifiers_change: self.on_modifiers_change.clone(),
            on_focus_change: self.on_focus_change.clone(),
            _marker: PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.child);
    }
}

struct KeyAreaWidget<V: View, R: Visual> {
    focus_policy: FocusPolicy,
    hit_policy: HitPolicy,
    disabled: bool,
    clip: bool,
    focus_presence: Presence,
    focus_reason: Option<FocusReason>,
    visual: VisualSlot<KeyState, R>,
    on_preview_key_down: Option<KeyCallback>,
    on_key_down: Option<KeyCallback>,
    on_key_up: Option<KeyCallback>,
    on_modifiers_change: Option<ModifiersCallback>,
    on_focus_change: Option<FocusCallback>,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View, R: Visual> KeyAreaWidget<V, R> {
    #[must_use]
    fn current_state(&self) -> KeyState {
        if self.disabled {
            KeyState {
                focused: false,
                focus_visible: false,
                disabled: true,
            }
        } else {
            let focused = self.focus_presence.is_within();
            KeyState {
                focused,
                focus_visible: focused && matches!(self.focus_reason, Some(FocusReason::Keyboard)),
                disabled: false,
            }
        }
    }
}

impl<V: View, R: Visual> Widget for KeyAreaWidget<V, R> {
    type V = KeyArea<V, R>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let clip_changed = self.clip != view.clip;
        self.focus_policy = view.focus_policy;
        self.hit_policy = view.hit_policy;
        self.disabled = view.disabled;
        self.clip = view.clip;
        self.on_preview_key_down = view.on_preview_key_down.clone();
        self.on_key_down = view.on_key_down.clone();
        self.on_key_up = view.on_key_up.clone();
        self.on_modifiers_change = view.on_modifiers_change.clone();
        self.on_focus_change = view.on_focus_change.clone();
        let mut dirty = self
            .visual
            .sync_resolver(view.visual.clone(), self.current_state());
        if clip_changed {
            dirty |= Dirty::RENDER;
        }
        dirty
    }

    fn hit_policy(&self) -> HitPolicy {
        if self.clip {
            HitPolicy::new(true, self.hit_policy.hits_self())
        } else {
            self.hit_policy
        }
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> bool {
        self.visual
            .hit_test_with::<ShapeStyle>(None, bounds, ray, ctx)
    }

    fn focus_policy(&self) -> FocusPolicy {
        if self.disabled {
            FocusPolicy::None
        } else {
            self.focus_policy
        }
    }

    fn preview_input(
        &mut self,
        _bounds: Bounds,
        event: &DeviceEvent,
        _ctx: &mut Context<'_>,
    ) -> InputEffect {
        if self.disabled {
            return InputEffect::default();
        }
        if let DeviceEventData::Keyboard(key) = event.event()
            && matches!(key.state, ElementState::Pressed(_))
            && let Some(cb) = &self.on_preview_key_down
        {
            return InputEffect {
                dirty: Dirty::empty(),
                propagation: cb(key),
                capture: PointerCapture::None,
            };
        }
        InputEffect::default()
    }

    fn input(
        &mut self,
        _bounds: Bounds,
        event: &DeviceEvent,
        _ctx: &mut Context<'_>,
    ) -> InputEffect {
        if self.disabled {
            return InputEffect::default();
        }
        match event.event() {
            DeviceEventData::Keyboard(key) => match key.state {
                ElementState::Pressed(_) => {
                    if let Some(cb) = &self.on_key_down {
                        return InputEffect {
                            dirty: Dirty::empty(),
                            propagation: cb(key),
                            capture: PointerCapture::None,
                        };
                    }
                }
                ElementState::Released(_) => {
                    if let Some(cb) = &self.on_key_up {
                        return InputEffect {
                            dirty: Dirty::empty(),
                            propagation: cb(key),
                            capture: PointerCapture::None,
                        };
                    }
                }
                ElementState::LongPressed(_) => {}
            },
            DeviceEventData::ModifiersChanged(mods) => {
                if let Some(cb) = &self.on_modifiers_change {
                    cb(*mods);
                }
            }
            _ => {}
        }
        InputEffect::default()
    }

    fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
        if let WidgetEvent::FocusChanged { presence, reason } = event {
            self.focus_presence = presence;
            self.focus_reason = Some(reason);
            if let Some(cb) = &self.on_focus_change {
                cb(FocusChange::new(presence, reason));
            }
            return self.visual.sync_state(self.current_state());
        }
        Dirty::empty()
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
            .render_with::<ShapeStyle>(None, self.clip, bounds, ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::pass::{input, layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::widget::{FocusReason, Presence};
    use matcha_window::event::device_event::{
        Code, DeviceEventState, Key, KeyboardState, Location, NamedKey,
    };
    use std::sync::Mutex;

    #[derive(Clone)]
    struct Leaf {
        reported: Measured,
        layout_bounds: Arc<Mutex<Vec<Bounds>>>,
    }

    impl Leaf {
        fn new(reported: Measured) -> (Self, Arc<Mutex<Vec<Bounds>>>) {
            let layout_bounds = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    reported,
                    layout_bounds: Arc::clone(&layout_bounds),
                },
                layout_bounds,
            )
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
            self.reported = view.reported;
            self.layout_bounds = Arc::clone(&view.layout_bounds);
            Dirty::empty()
        }

        fn measure(
            &self,
            _: Constraints,
            _: MeasureChildren<'_, ()>,
            _: &mut Context<'_>,
        ) -> Measured {
            self.reported
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            _: Children<'_, ()>,
            _: &mut Context<'_>,
        ) -> LayoutEffect {
            self.layout_bounds.lock().expect("bounds lock").push(bounds);
            LayoutEffect::Unchanged
        }

        fn render(&self, _: Bounds, _: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    struct Pair<A: View, B: View> {
        first: A,
        second: B,
    }

    impl<A: View, B: View> View for Pair<A, B> {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            PairWidget::<A, B>(PhantomData)
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            children.child(&self.first);
            children.child(&self.second);
        }
    }

    struct PairWidget<A: View, B: View>(PhantomData<fn() -> (A, B)>);

    impl<A: View, B: View> Widget for PairWidget<A, B> {
        type V = Pair<A, B>;

        fn update(&mut self, _view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            Dirty::empty()
        }

        fn measure(
            &self,
            constraints: Constraints,
            mut children: MeasureChildren<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> Measured {
            children.for_each(|_, mut child| {
                let _ = child.measure(constraints, ctx);
            });
            Measured::exact(Bounds::xy(200.0, 100.0))
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            mut children: Children<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            let mut idx = 0usize;
            children.for_each(|_, mut child| {
                let x = (idx as f32) * 100.0;
                child.layout(
                    Position {
                        bounds: Bounds::new(100.0, bounds.y, bounds.z),
                        affine: Matrix4::new_translation(&nalgebra::Vector3::new(x, 0.0, 0.0)),
                    },
                    ctx,
                );
                idx += 1;
            });
            LayoutEffect::Unchanged
        }

        fn render(&self, _: Bounds, _: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    fn key_event(
        device: &mut DeviceEventState,
        code: Code,
        logical_key: Key,
        state: ElementState,
    ) -> DeviceEvent {
        device
            .process(DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
                physical_key: code,
                logical_key,
                text: None,
                location: Location::Standard,
                state,
                repeat: false,
                snapshot: KeyboardState::default(),
            })))
            .expect("keyboard event")
    }

    #[test]
    fn key_area_passes_through_layout_preserving_z_and_renders_headless() {
        let child_m = Measured::new(
            Bounds::new(10.0, 20.0, 1.0),
            Bounds::new(30.0, 40.0, 2.0),
            Bounds::new(50.0, 60.0, 3.0),
        );
        let (leaf, bounds_log) = Leaf::new(child_m);
        let area = KeyArea::new(leaf)
            .hit_policy(HitPolicy::PASSTHROUGH)
            .key(99)
            .label("shortcut-scope");

        assert_eq!(View::key(&area), Some(99));
        assert_eq!(View::label(&area), Some("shortcut-scope"));

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&area, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::new(80.0, 60.0, 5.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");

        assert_eq!(
            *bounds_log.lock().expect("bounds lock"),
            vec![Bounds::new(80.0, 60.0, 5.0)]
        );
        assert!(scene.phases[0].objects.is_empty());
        assert!(scene.pixel_masks.is_empty());

        // Callback-only update must return Dirty::empty() and not trigger relayout.
        let updated = KeyArea::new(Leaf {
            reported: child_m,
            layout_bounds: Arc::clone(&bounds_log),
        })
        .hit_policy(HitPolicy::PASSTHROUGH)
        .on_key_down(|_| Propagation::Continue)
        .key(99);
        tree.update(&updated, env, &mut services);
        layout::layout(&mut tree, Bounds::new(80.0, 60.0, 5.0), env, &mut services);
        assert_eq!(bounds_log.lock().expect("bounds lock").len(), 1);
    }

    #[test]
    fn preview_interception_vs_bubble_order_and_key_up_modifiers() {
        let log = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let mods_log = Arc::new(Mutex::new(Vec::<Modifiers>::new()));

        let make_tree_view = |intercept_preview: bool, stop_inner: bool| {
            let l1 = Arc::clone(&log);
            let l2 = Arc::clone(&log);
            let l3 = Arc::clone(&log);
            let l4 = Arc::clone(&log);
            let m1 = Arc::clone(&mods_log);

            let (leaf, _) = Leaf::new(Measured::exact(Bounds::xy(100.0, 100.0)));
            let inner = KeyArea::new(leaf)
                .auto_focus(true)
                .on_key_down(move |_| {
                    l2.lock().expect("log lock").push("inner-down");
                    if stop_inner {
                        Propagation::Stop
                    } else {
                        Propagation::Continue
                    }
                })
                .on_key_up(move |_| {
                    l4.lock().expect("log lock").push("inner-up");
                    Propagation::Continue
                })
                .on_modifiers_change(move |mods| {
                    m1.lock().expect("mods lock").push(mods);
                });

            KeyArea::new(inner)
                .on_preview_key_down(move |_| {
                    l1.lock().expect("log lock").push("outer-preview");
                    if intercept_preview {
                        Propagation::Stop
                    } else {
                        Propagation::Continue
                    }
                })
                .on_key_down(move |_| {
                    l3.lock().expect("log lock").push("outer-down");
                    Propagation::Continue
                })
        };

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        let mut device = DeviceEventState::default();

        // 1. Preview returns Stop -> cancels inner & outer bubble.
        tree.update(&make_tree_view(true, false), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
        let _ = input::sync_input_state(&mut tree, env, &mut services);

        let down = key_event(
            &mut device,
            Code::KeyA,
            Key::Character("a".into()),
            ElementState::Pressed(0),
        );
        let eff = input::input(&mut tree, &down, env, &mut services);
        assert_eq!(eff.propagation, Propagation::Stop);
        assert_eq!(*log.lock().expect("log lock"), vec!["outer-preview"]);

        let up = key_event(
            &mut device,
            Code::KeyA,
            Key::Character("a".into()),
            ElementState::Released(0),
        );
        let _ = input::input(&mut tree, &up, env, &mut services);
        assert_eq!(
            *log.lock().expect("log lock"),
            vec!["outer-preview", "inner-up"]
        );

        // 2. Preview returns Continue, inner returns Continue -> outer-preview, inner-down, outer-down.
        log.lock().expect("log lock").clear();
        tree.update(&make_tree_view(false, false), env, &mut services);
        let down2 = key_event(
            &mut device,
            Code::KeyB,
            Key::Character("b".into()),
            ElementState::Pressed(0),
        );
        let eff2 = input::input(&mut tree, &down2, env, &mut services);
        assert_eq!(eff2.propagation, Propagation::Continue);
        assert_eq!(
            *log.lock().expect("log lock"),
            vec!["outer-preview", "inner-down", "outer-down"]
        );

        // 3. Preview returns Continue, inner returns Stop -> outer-down skipped.
        log.lock().expect("log lock").clear();
        tree.update(&make_tree_view(false, true), env, &mut services);
        let down3 = key_event(
            &mut device,
            Code::KeyC,
            Key::Character("c".into()),
            ElementState::Pressed(0),
        );
        let eff3 = input::input(&mut tree, &down3, env, &mut services);
        assert_eq!(eff3.propagation, Propagation::Stop);
        assert_eq!(
            *log.lock().expect("log lock"),
            vec!["outer-preview", "inner-down"]
        );

        // 4. ModifiersChanged delivered to focused KeyArea.
        let mods_evt = device
            .process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
                Modifiers::CONTROL | Modifiers::SHIFT,
            )))
            .expect("modifiers event");
        let _ = input::input(&mut tree, &mods_evt, env, &mut services);
        assert_eq!(
            *mods_log.lock().expect("mods lock"),
            vec![Modifiers::CONTROL | Modifiers::SHIFT]
        );
    }

    #[test]
    fn tab_traversal_cooperates_with_continue_and_blocks_on_stop() {
        let focus_a = Arc::new(Mutex::new(Vec::<FocusChange>::new()));
        let focus_b = Arc::new(Mutex::new(Vec::<FocusChange>::new()));

        let make_pair = |block_tab_on_a: bool| {
            let fa = Arc::clone(&focus_a);
            let fb = Arc::clone(&focus_b);
            let (leaf_a, _) = Leaf::new(Measured::exact(Bounds::xy(100.0, 100.0)));
            let (leaf_b, _) = Leaf::new(Measured::exact(Bounds::xy(100.0, 100.0)));
            Pair {
                first: KeyArea::new(leaf_a)
                    .focus_policy(FocusPolicy::TabStop)
                    .auto_focus(true)
                    .on_key_down(move |k| {
                        if block_tab_on_a && k.logical_key == Key::Named(NamedKey::Tab) {
                            Propagation::Stop
                        } else {
                            Propagation::Continue
                        }
                    })
                    .on_focus_change(move |fc| fa.lock().expect("fa lock").push(fc)),
                second: KeyArea::new(leaf_b)
                    .focus_policy(FocusPolicy::TabStop)
                    .on_focus_change(move |fc| fb.lock().expect("fb lock").push(fc)),
            }
        };

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        let mut device = DeviceEventState::default();

        // Start with Tab blocked on A.
        tree.update(&make_pair(true), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 100.0), env, &mut services);
        let _ = input::sync_input_state(&mut tree, env, &mut services);

        assert_eq!(
            *focus_a.lock().expect("fa lock"),
            vec![FocusChange::new(Presence::Direct, FocusReason::Programmatic)]
        );
        assert!(focus_b.lock().expect("fb lock").is_empty());

        let tab_press = key_event(
            &mut device,
            Code::Tab,
            Key::Named(NamedKey::Tab),
            ElementState::Pressed(0),
        );
        let _ = input::input(&mut tree, &tab_press, env, &mut services);
        let tab_release = key_event(
            &mut device,
            Code::Tab,
            Key::Named(NamedKey::Tab),
            ElementState::Released(0),
        );
        let _ = input::input(&mut tree, &tab_release, env, &mut services);

        // Tab was stopped -> focus stayed on A.
        assert!(focus_b.lock().expect("fb lock").is_empty());

        // Now allow Tab to continue -> focus moves from A to B with FocusReason::Keyboard.
        tree.update(&make_pair(false), env, &mut services);
        let tab_press2 = key_event(
            &mut device,
            Code::Tab,
            Key::Named(NamedKey::Tab),
            ElementState::Pressed(0),
        );
        let _ = input::input(&mut tree, &tab_press2, env, &mut services);

        assert_eq!(
            *focus_b.lock().expect("fb lock"),
            vec![FocusChange::new(Presence::Direct, FocusReason::Keyboard)]
        );
        assert!(focus_b.lock().expect("fb lock")[0].is_focus_visible());
        assert_eq!(
            focus_a.lock().expect("fa lock").last().copied(),
            Some(FocusChange::new(Presence::None, FocusReason::Keyboard))
        );
    }

    #[test]
    fn disabled_suppresses_auto_focus_input_and_drops_existing_focus() {
        let focus_log = Arc::new(Mutex::new(Vec::<FocusChange>::new()));
        let key_hits = Arc::new(Mutex::new(0usize));

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        let mut device = DeviceEventState::default();

        // auto_focus + disabled on build must not acquire focus.
        {
            let fl = Arc::clone(&focus_log);
            let (leaf, _) = Leaf::new(Measured::exact(Bounds::xy(100.0, 100.0)));
            let view = KeyArea::new(leaf)
                .auto_focus(true)
                .disabled(true)
                .on_focus_change(move |fc| fl.lock().expect("fl lock").push(fc));
            tree.update(&view, env, &mut services);
            let _ = poll::poll(&mut tree, env, &mut services);
            layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);
            let _ = input::sync_input_state(&mut tree, env, &mut services);
            assert!(focus_log.lock().expect("fl lock").is_empty());
        }

        // Fresh tree: enabled auto_focus acquires focus, then toggling disabled drops it and suppresses keys.
        let mut tree2 = Tree::new();
        let mut services2 = Services::new();
        let make_view = |disabled: bool| {
            let fl = Arc::clone(&focus_log);
            let kh = Arc::clone(&key_hits);
            let (leaf, _) = Leaf::new(Measured::exact(Bounds::xy(100.0, 100.0)));
            KeyArea::new(leaf)
                .auto_focus(true)
                .disabled(disabled)
                .on_focus_change(move |fc| fl.lock().expect("fl lock").push(fc))
                .on_key_down(move |_| {
                    *kh.lock().expect("kh lock") += 1;
                    Propagation::Stop
                })
        };

        tree2.update(&make_view(false), env, &mut services2);
        let _ = poll::poll(&mut tree2, env, &mut services2);
        layout::layout(&mut tree2, Bounds::xy(100.0, 100.0), env, &mut services2);
        let _ = input::sync_input_state(&mut tree2, env, &mut services2);
        assert_eq!(
            *focus_log.lock().expect("fl lock"),
            vec![FocusChange::new(Presence::Direct, FocusReason::Programmatic)]
        );

        let down = key_event(
            &mut device,
            Code::KeyX,
            Key::Character("x".into()),
            ElementState::Pressed(0),
        );
        let _ = input::input(&mut tree2, &down, env, &mut services2);
        assert_eq!(*key_hits.lock().expect("kh lock"), 1);

        // Toggle disabled -> focus is dropped and further key presses are ignored.
        tree2.update(&make_view(true), env, &mut services2);
        let _ = input::sync_input_state(&mut tree2, env, &mut services2);
        assert_eq!(
            focus_log.lock().expect("fl lock").last().copied(),
            Some(FocusChange::new(Presence::None, FocusReason::Programmatic))
        );

        let down2 = key_event(
            &mut device,
            Code::KeyY,
            Key::Character("y".into()),
            ElementState::Pressed(0),
        );
        let _ = input::input(&mut tree2, &down2, env, &mut services2);
        assert_eq!(*key_hits.lock().expect("kh lock"), 1);
    }

    #[derive(Clone)]
    struct StateCountingVisual {
        tag: KeyState,
        paints: Arc<std::sync::atomic::AtomicUsize>,
        observed: Arc<Mutex<Vec<KeyState>>>,
    }

    impl PartialEq for StateCountingVisual {
        fn eq(&self, other: &Self) -> bool {
            self.tag == other.tag
        }
    }

    impl Visual for StateCountingVisual {
        fn paint(
            &self,
            _bounds: Bounds,
            _ctx: &mut Context<'_>,
            _sink: &mut crate::model::PaintSink<'_>,
        ) {
            self.paints.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.observed.lock().expect("observed lock").push(self.tag);
        }
    }

    #[test]
    fn key_area_visual_tracks_focus_focus_visible_disabled_and_caches_partial_eq() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let paints_a = Arc::new(AtomicUsize::new(0));
        let observed_a = Arc::new(Mutex::new(Vec::<KeyState>::new()));
        let paints_b = Arc::new(AtomicUsize::new(0));
        let observed_b = Arc::new(Mutex::new(Vec::<KeyState>::new()));

        let make_pair = |disable_b: bool, ignore_focus_visible_on_b: bool| {
            let pa = Arc::clone(&paints_a);
            let oa = Arc::clone(&observed_a);
            let pb = Arc::clone(&paints_b);
            let ob = Arc::clone(&observed_b);
            let (leaf_a, _) = Leaf::new(Measured::exact(Bounds::xy(100.0, 100.0)));
            let (leaf_b, _) = Leaf::new(Measured::exact(Bounds::xy(100.0, 100.0)));

            Pair {
                first: KeyArea::new(leaf_a)
                    .focus_policy(FocusPolicy::TabStop)
                    .auto_focus(true)
                    .visual(move |state| StateCountingVisual {
                        tag: state,
                        paints: Arc::clone(&pa),
                        observed: Arc::clone(&oa),
                    }),
                second: KeyArea::new(leaf_b)
                    .focus_policy(FocusPolicy::TabStop)
                    .disabled(disable_b)
                    .visual(move |state| {
                        let tag = if ignore_focus_visible_on_b {
                            KeyState {
                                focus_visible: false,
                                ..state
                            }
                        } else {
                            state
                        };
                        StateCountingVisual {
                            tag,
                            paints: Arc::clone(&pb),
                            observed: Arc::clone(&ob),
                        }
                    }),
            }
        };

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        let mut device = DeviceEventState::default();

        // Build + auto_focus programmatic on A.
        tree.update(&make_pair(false, false), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 100.0), env, &mut services);
        let _ = input::sync_input_state(&mut tree, env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("render succeeds");

        assert_eq!(paints_a.load(Ordering::Relaxed), 1);
        assert_eq!(
            *observed_a.lock().expect("oa lock"),
            vec![KeyState {
                focused: true,
                focus_visible: false,
                disabled: false,
            }]
        );
        assert_eq!(paints_b.load(Ordering::Relaxed), 1);
        assert_eq!(
            *observed_b.lock().expect("ob lock"),
            vec![KeyState {
                focused: false,
                focus_visible: false,
                disabled: false,
            }]
        );

        // Second render without state change -> no re-paint.
        let _ = render::render(&mut tree, env, &mut services).expect("render succeeds");
        assert_eq!(paints_a.load(Ordering::Relaxed), 1);
        assert_eq!(paints_b.load(Ordering::Relaxed), 1);

        // Update with fresh closures yielding equal visuals -> PartialEq cache hit -> no re-paint.
        tree.update(&make_pair(false, false), env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("render succeeds");
        assert_eq!(paints_a.load(Ordering::Relaxed), 1);
        assert_eq!(paints_b.load(Ordering::Relaxed), 1);

        // Tab from A to B -> A loses focus, B gains keyboard focus (focus_visible = true).
        let tab = key_event(
            &mut device,
            Code::Tab,
            Key::Named(NamedKey::Tab),
            ElementState::Pressed(0),
        );
        let _ = input::input(&mut tree, &tab, env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("render succeeds");

        assert_eq!(paints_a.load(Ordering::Relaxed), 2);
        assert_eq!(
            observed_a.lock().expect("oa lock").last().copied(),
            Some(KeyState {
                focused: false,
                focus_visible: false,
                disabled: false,
            })
        );
        assert_eq!(paints_b.load(Ordering::Relaxed), 2);
        assert_eq!(
            observed_b.lock().expect("ob lock").last().copied(),
            Some(KeyState {
                focused: true,
                focus_visible: true,
                disabled: false,
            })
        );

        // Update B's resolver so it now ignores focus_visible -> resolved visual changes -> re-paints B once.
        tree.update(&make_pair(false, true), env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("render succeeds");
        assert_eq!(paints_a.load(Ordering::Relaxed), 2);
        assert_eq!(paints_b.load(Ordering::Relaxed), 3);

        // Disable B while focused -> KeyState immediately reports disabled=true, focused=false, focus_visible=false.
        tree.update(&make_pair(true, false), env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("render succeeds");
        assert_eq!(paints_b.load(Ordering::Relaxed), 4);
        assert_eq!(
            observed_b.lock().expect("ob lock").last().copied(),
            Some(KeyState {
                focused: false,
                focus_visible: false,
                disabled: true,
            })
        );

        // Dropping focus in sync_input_state while disabled produces the same KeyState -> no extra paint.
        let _ = input::sync_input_state(&mut tree, env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("render succeeds");
        assert_eq!(paints_b.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn key_area_visual_clip_masks_render_and_clips_pointer_hits() {
        use crate::model::Color;
        use matcha_window::event::device_event::MouseInput;
        use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;

        #[derive(Debug, Clone)]
        struct ClickCountingLeaf {
            clicks: Arc<Mutex<usize>>,
        }

        impl View for ClickCountingLeaf {
            type ChildData = ();

            fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
                self.clone()
            }
        }

        impl Widget for ClickCountingLeaf {
            type V = Self;

            fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
                self.clicks = Arc::clone(&view.clicks);
                Dirty::empty()
            }

            fn hit_policy(&self) -> HitPolicy {
                HitPolicy::OPAQUE
            }

            fn input(
                &mut self,
                _bounds: Bounds,
                event: &DeviceEvent,
                _ctx: &mut Context<'_>,
            ) -> InputEffect {
                if event.on_click(|_| ()).is_some() {
                    *self.clicks.lock().expect("clicks lock") += 1;
                    return InputEffect {
                        dirty: Dirty::empty(),
                        propagation: Propagation::Stop,
                        capture: PointerCapture::None,
                    };
                }
                InputEffect::default()
            }

            fn measure(
                &self,
                _: Constraints,
                _: MeasureChildren<'_, ()>,
                _: &mut Context<'_>,
            ) -> Measured {
                Measured::exact(Bounds::xy(100.0, 100.0))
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

        let clicks = Arc::new(Mutex::new(0usize));
        let make_view = |clip: bool| {
            KeyArea::new(ClickCountingLeaf {
                clicks: Arc::clone(&clicks),
            })
            .hit_policy(HitPolicy::PASSTHROUGH)
            .visual(|state| {
                let color = if state.focused {
                    Color::WHITE
                } else {
                    Color::BLACK
                };
                ShapeStyle::circle().fill(color)
            })
            .clip(clip)
        };

        // Clone & Debug sanity check on KeyArea with visual resolver.
        let view_clipped = make_view(true);
        let cloned = view_clipped.clone();
        assert!(format!("{cloned:?}").contains("has_visual: true"));

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&view_clipped, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 100.0), env, &mut services);

        let scene_clipped = render::render(&mut tree, env, &mut services).expect("render succeeds");
        assert!(!scene_clipped.phases[0].objects.is_empty());
        assert!(!scene_clipped.pixel_masks.is_empty());

        let click_at = |tree: &mut Tree, services: &mut Services, pos: [f32; 2]| {
            let mut device = DeviceEventState::default();
            let moved = device
                .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                    dragging_from_primary: None,
                    dragging_from_secondary: None,
                    dragging_from_middle: None,
                    event: Some(MouseInput::Moved { position: pos }),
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
        };

        // Corner (2, 2) is outside inscribed circle -> clipped away from child!
        click_at(&mut tree, &mut services, [2.0, 2.0]);
        assert_eq!(*clicks.lock().expect("clicks lock"), 0);

        // Center (50, 50) is inside circle -> reaches child!
        click_at(&mut tree, &mut services, [50.0, 50.0]);
        assert_eq!(*clicks.lock().expect("clicks lock"), 1);

        // Disabling clip triggers Dirty::RENDER and removes the pixel mask, allowing corner clicks.
        tree.update(&make_view(false), env, &mut services);
        let scene_unclipped =
            render::render(&mut tree, env, &mut services).expect("render succeeds");
        assert!(scene_unclipped.pixel_masks.is_empty());

        click_at(&mut tree, &mut services, [2.0, 2.0]);
        assert_eq!(*clicks.lock().expect("clicks lock"), 2);
    }

    #[test]
    fn unfocusable_auto_focus_sibling_does_not_clobber_focus_request() {
        let first_focus = Arc::new(Mutex::new(Vec::<FocusChange>::new()));
        let second_focus = Arc::new(Mutex::new(Vec::<FocusChange>::new()));
        let first_cb = Arc::clone(&first_focus);
        let second_cb = Arc::clone(&second_focus);

        let (leaf_a, _) = Leaf::new(Measured::exact(Bounds::xy(100.0, 100.0)));
        let (leaf_b, _) = Leaf::new(Measured::exact(Bounds::xy(100.0, 100.0)));

        let view = Pair {
            first: KeyArea::new(leaf_a)
                .focus_policy(FocusPolicy::TabStop)
                .auto_focus(true)
                .on_focus_change(move |fc| first_cb.lock().expect("first lock").push(fc)),
            second: KeyArea::new(leaf_b)
                .focus_policy(FocusPolicy::None)
                .auto_focus(true)
                .on_focus_change(move |fc| second_cb.lock().expect("second lock").push(fc)),
        };

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&view, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 100.0), env, &mut services);
        let _ = input::sync_input_state(&mut tree, env, &mut services);

        assert_eq!(
            *first_focus.lock().expect("first lock"),
            vec![FocusChange::new(Presence::Direct, FocusReason::Programmatic)]
        );
        assert!(second_focus.lock().expect("second lock").is_empty());
    }
}
