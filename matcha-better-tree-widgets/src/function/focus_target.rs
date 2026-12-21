//! Headless programmatic focus-target wrapper ([`FocusTarget`]).
//!
//! `FocusTarget` binds a [`FocusHandle`] to any child [`View`] via [`Widget::focus_handle`]
//! with zero layout, visual, or pointer hit-testing overhead ([`HitPolicy::PASSTHROUGH`],
//! [`FocusPolicy::None`]). Calling [`Context::request_focus_for`] or
//! [`Context::transfer_focus_for`] with that handle automatically resolves through non-focusable
//! wrappers to the first focusable descendant (for example, `FocusTarget` -> `Field` ->
//! `TextField` -> `TextInput`).

use std::marker::PhantomData;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, Dirty, Draw, FocusHandle, FocusPolicy, HitPolicy, LayoutEffect, MeasureChildren,
    View, Widget,
};
use nalgebra::Matrix4;

/// Headless single-child [`View`] binding a [`FocusHandle`] for cross-subtree programmatic
/// focus requests and transfers.
///
/// Uses [`HitPolicy::PASSTHROUGH`] and [`FocusPolicy::None`] so pointer hit-testing and click
/// behavior of `child` are completely unaffected.
#[derive(Debug, Clone)]
pub struct FocusTarget<V: View> {
    handle: FocusHandle,
    child: V,
    key: Option<u64>,
    label: Option<String>,
}

impl<V: View> FocusTarget<V> {
    /// Creates a `FocusTarget` binding `handle` to `child`.
    #[must_use]
    pub fn new(handle: FocusHandle, child: V) -> Self {
        Self {
            handle,
            child,
            key: None,
            label: None,
        }
    }

    /// Assigns an explicit sibling reconciliation key.
    #[must_use]
    pub fn with_key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }

    /// Assigns a diagnostic label for this node.
    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

impl<V: View> View for FocusTarget<V> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        FocusTargetWidget::<V> {
            handle: self.handle,
            _marker: PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.child);
    }
}

struct FocusTargetWidget<V: View> {
    handle: FocusHandle,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View> Widget for FocusTargetWidget<V> {
    type V = FocusTarget<V>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        self.handle = view.handle;
        Dirty::empty()
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::PASSTHROUGH
    }

    fn focus_policy(&self) -> FocusPolicy {
        FocusPolicy::None
    }

    fn focus_handle(&self) -> Option<FocusHandle> {
        Some(self.handle)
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

    fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
        Draw::default()
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::pass::{input, layout, poll};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::widget::AnyView;
    use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
    use matcha_window::event::device_event::{
        Code, DeviceEvent, DeviceEventData, DeviceEventState, ElementState, Key, KeyInput,
        KeyboardState, Location, MouseInput, NamedKey,
    };
    use nalgebra::Vector3;

    use super::*;
    use crate::control::{Button, Field, TextField};
    use crate::function::{FunctionExt, TextState};
    use crate::model::{GenericFamily, TextEngine};

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum FocusCommand {
        None,
        Request(FocusHandle),
        Transfer(FocusHandle),
    }

    /// Test-only focusable sender widget that invokes `request_focus_for` or
    /// `transfer_focus_for` on `update` when `seq` advances.
    struct FocusCommander {
        key: u64,
        auto_focus: bool,
        seq: u64,
        cmd: FocusCommand,
    }

    impl FocusCommander {
        fn new(key: u64, auto_focus: bool, seq: u64, cmd: FocusCommand) -> Self {
            Self {
                key,
                auto_focus,
                seq,
                cmd,
            }
        }
    }

    impl View for FocusCommander {
        type ChildData = ();

        fn key(&self) -> Option<u64> {
            Some(self.key)
        }

        fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            if self.auto_focus {
                ctx.context().request_focus();
            }
            FocusCommanderWidget { last_seq: self.seq }
        }
    }

    struct FocusCommanderWidget {
        last_seq: u64,
    }

    impl Widget for FocusCommanderWidget {
        type V = FocusCommander;

        fn update(&mut self, view: &Self::V, ctx: &mut Context<'_>) -> Dirty {
            if view.seq != self.last_seq {
                self.last_seq = view.seq;
                match view.cmd {
                    FocusCommand::None => {}
                    FocusCommand::Request(handle) => ctx.request_focus_for(handle),
                    FocusCommand::Transfer(handle) => ctx.transfer_focus_for(handle),
                }
            }
            Dirty::empty()
        }

        fn hit_policy(&self) -> HitPolicy {
            HitPolicy::OPAQUE
        }

        fn focus_policy(&self) -> FocusPolicy {
            FocusPolicy::TabStop
        }

        fn measure(
            &self,
            _constraints: Constraints,
            _children: MeasureChildren<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> Measured {
            let size = Bounds::xy(100.0, 30.0);
            Measured {
                min: size,
                preferred: size,
                max: size,
            }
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

    /// Minimal test-only vertical stack (avoids importing `crate::layout` inside `function`).
    struct VGroup {
        children: Vec<Box<dyn AnyView>>,
    }

    impl VGroup {
        fn new(children: Vec<Box<dyn AnyView>>) -> Self {
            Self { children }
        }
    }

    impl View for VGroup {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            VGroupWidget
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            for child in &self.children {
                children.child(&**child);
            }
        }
    }

    struct VGroupWidget;

    impl Widget for VGroupWidget {
        type V = VGroup;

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
            Measured {
                min: Bounds::xy(300.0, 300.0),
                preferred: Bounds::xy(300.0, 300.0),
                max: Bounds::xy(300.0, 300.0),
            }
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            mut children: Children<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            let mut y = 0.0_f32;
            children.for_each(|_, mut child| {
                let m = child.measure(
                    Constraints::new([0.0, bounds.x], [0.0, bounds.y], [0.0, bounds.z]),
                    ctx,
                );
                let w = m.preferred.x.min(bounds.x);
                let h = m.preferred.y.min((bounds.y - y).max(0.0));
                child.layout(
                    Position {
                        bounds: Bounds::new(w, h, bounds.z),
                        affine: Matrix4::new_translation(&Vector3::new(0.0, y, 0.0)),
                    },
                    ctx,
                );
                y += h + 10.0;
            });
            LayoutEffect::Unchanged
        }

        fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    fn test_services() -> Services {
        let mut services = Services::new();
        let font_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../matcha-web/src/assets/NotoSansJP-VF.ttf");
        let engine = if let Ok(bytes) = std::fs::read(&font_path) {
            let engine = TextEngine::empty();
            let count = engine.register_font_bytes(bytes);
            assert!(count > 0);
            assert!(engine.set_generic_family(GenericFamily::SansSerif, "Noto Sans JP"));
            engine
        } else {
            TextEngine::new()
        };
        services.insert_resource(engine);
        services
    }

    fn sync_tree<V: View>(tree: &mut Tree, view: &V, env: FrameEnv, services: &mut Services) {
        tree.update(view, env, services);
        let _ = poll::poll(tree, env, services);
        layout::layout(tree, Bounds::xy(300.0, 300.0), env, services);
        let _ = input::sync_input_state(tree, env, services);
    }

    fn press_key(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        code: Code,
        logical_key: Key,
        text: Option<&str>,
        env: FrameEnv,
        services: &mut Services,
    ) {
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
                physical_key: code,
                logical_key,
                text: text.map(str::to_owned),
                location: Location::Standard,
                state: ElementState::Pressed(0),
                repeat: false,
                snapshot: KeyboardState::default(),
            })))
            .expect("key");
        let _ = input::input(tree, &ev, env, services);
    }

    fn click_at(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        pos: [f32; 2],
        env: FrameEnv,
        services: &mut Services,
    ) {
        let mv = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position: pos }),
            }))
            .expect("move");
        let _ = input::input(tree, &mv, env, services);

        let down = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Pressed(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("down");
        let _ = input::input(tree, &down, env, services);

        let up = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Released(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("up");
        let _ = input::input(tree, &up, env, services);
    }

    #[test]
    fn builders_and_metadata_work() {
        let handle = FocusHandle::new();
        let target = FocusTarget::new(handle, TextField::new())
            .with_key(7)
            .with_label("email-target");

        assert_eq!(View::key(&target), Some(7));
        assert_eq!(View::label(&target), Some("email-target"));
        assert_eq!(target.handle, handle);
        assert!(format!("{target:?}").contains("FocusTarget"));
    }

    #[test]
    fn request_focus_for_resolves_text_field_labeled_field_and_button() {
        let tf_handle = FocusHandle::new();
        let field_handle = FocusHandle::new();
        let btn_handle = FocusHandle::new();

        let tf_state = TextState::new();
        let field_state = TextState::new();
        let clicks = Arc::new(AtomicUsize::new(0));

        let build_root = |seq: u64, cmd: FocusCommand| {
            let clicks_c = Arc::clone(&clicks);
            VGroup::new(vec![
                Box::new(FocusCommander::new(1, false, seq, cmd)),
                Box::new(
                    TextField::with_state(tf_state.clone())
                        .focus_target(tf_handle)
                        .with_key(2),
                ),
                Box::new(
                    Field::labeled("Email", TextField::with_state(field_state.clone()))
                        .focus_target(field_handle)
                        .with_key(3),
                ),
                Box::new(
                    Button::new("Submit")
                        .on_click(move || {
                            clicks_c.fetch_add(1, Ordering::SeqCst);
                        })
                        .focus_target(btn_handle)
                        .with_key(4),
                ),
            ])
        };

        let env = FrameEnv::default();
        let mut services = test_services();
        let mut tree = Tree::new();
        let mut device = DeviceEventState::default();

        sync_tree(&mut tree, &build_root(0, FocusCommand::None), env, &mut services);

        // 1. Focus wrapped TextField via request_focus_for.
        sync_tree(
            &mut tree,
            &build_root(1, FocusCommand::Request(tf_handle)),
            env,
            &mut services,
        );
        press_key(
            &mut device,
            &mut tree,
            Code::KeyA,
            Key::Character("a".into()),
            Some("a"),
            env,
            &mut services,
        );
        assert_eq!(tf_state.text(), "a");
        assert_eq!(field_state.text(), "");

        // 2. Focus wrapped Field::labeled(..., TextField::new()) via request_focus_for.
        sync_tree(
            &mut tree,
            &build_root(2, FocusCommand::Request(field_handle)),
            env,
            &mut services,
        );
        press_key(
            &mut device,
            &mut tree,
            Code::KeyB,
            Key::Character("b".into()),
            Some("b"),
            env,
            &mut services,
        );
        assert_eq!(tf_state.text(), "a");
        assert_eq!(field_state.text(), "b");

        // 3. Focus wrapped Button via request_focus_for and activate with Enter.
        sync_tree(
            &mut tree,
            &build_root(3, FocusCommand::Request(btn_handle)),
            env,
            &mut services,
        );
        press_key(
            &mut device,
            &mut tree,
            Code::Enter,
            Key::Named(NamedKey::Enter),
            None,
            env,
            &mut services,
        );
        assert_eq!(clicks.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn transfer_focus_for_respects_ownership_and_preserves_pointer_clicks() {
        let target_handle = FocusHandle::new();
        let field_state = TextState::new();
        let clicks = Arc::new(AtomicUsize::new(0));

        let build_root = |seq: u64, cmd: FocusCommand, commander_focused: bool| {
            let clicks_c = Arc::clone(&clicks);
            VGroup::new(vec![
                Box::new(FocusCommander::new(1, commander_focused, seq, cmd)),
                Box::new(
                    Field::labeled("Target", TextField::with_state(field_state.clone()))
                        .focus_target(target_handle)
                        .with_key(2),
                ),
                Box::new(
                    Button::new("Click Me")
                        .on_click(move || {
                            clicks_c.fetch_add(1, Ordering::SeqCst);
                        })
                        .focus_target(FocusHandle::new())
                        .with_key(3),
                ),
            ])
        };

        let env = FrameEnv::default();
        let mut services = test_services();
        let mut tree = Tree::new();
        let mut device = DeviceEventState::default();

        // Mount with commander NOT focused: transfer_focus_for must be a silent no-op.
        sync_tree(
            &mut tree,
            &build_root(0, FocusCommand::None, false),
            env,
            &mut services,
        );
        sync_tree(
            &mut tree,
            &build_root(1, FocusCommand::Transfer(target_handle), false),
            env,
            &mut services,
        );
        press_key(
            &mut device,
            &mut tree,
            Code::KeyX,
            Key::Character("x".into()),
            Some("x"),
            env,
            &mut services,
        );
        assert_eq!(
            field_state.text(),
            "",
            "transfer_focus_for must not steal focus when caller is unfocused"
        );

        // Click commander at (20, 15) so it owns focus, then transfer_focus_for succeeds.
        click_at(&mut device, &mut tree, [20.0, 15.0], env, &mut services);
        sync_tree(
            &mut tree,
            &build_root(2, FocusCommand::Transfer(target_handle), false),
            env,
            &mut services,
        );
        press_key(
            &mut device,
            &mut tree,
            Code::KeyZ,
            Key::Character("z".into()),
            Some("z"),
            env,
            &mut services,
        );
        assert_eq!(
            field_state.text(),
            "z",
            "transfer_focus_for must move focus into wrapped Field/TextField when caller owns focus"
        );

        // Pointer click on the FocusTarget-wrapped Button still fires on_click normally,
        // and clicking empty space outside (290, 290) blurs without FocusTarget intercepting.
        click_at(&mut device, &mut tree, [290.0, 290.0], env, &mut services);
        press_key(
            &mut device,
            &mut tree,
            Code::KeyQ,
            Key::Character("q".into()),
            Some("q"),
            env,
            &mut services,
        );
        assert_eq!(
            field_state.text(),
            "z",
            "FocusTarget uses HitPolicy::PASSTHROUGH and FocusPolicy::None, so empty clicks blur normally"
        );
        assert_eq!(clicks.load(Ordering::SeqCst), 0);
    }
}
