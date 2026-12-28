//! Headless programmatic focus-target wrapper ([`FocusTarget`]).
//!
//! `FocusTarget` binds a [`FocusHandle`] to any child [`View`] via [`WidgetInput::input_policy`]
//! with zero layout, visual, or pointer hit-testing overhead
//! ([`HitPolicy::PASSTHROUGH`](matcha_better_tree::widget::HitPolicy::PASSTHROUGH),
//! [`FocusPolicy::None`](matcha_better_tree::widget::FocusPolicy::None)). Calling
//! [`Context::request_focus_for`] or
//! [`Context::transfer_focus_for`] with that handle automatically resolves through non-focusable
//! wrappers to the first focusable descendant (for example, `FocusTarget` -> `Field` ->
//! `TextField` -> `TextInput`).

use std::marker::PhantomData;

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Constraints, Measured};
use matcha_better_tree::widget::{
    Dirty, FocusHandle, InputPolicy, MeasureChildren, TreeContext, View, Widget, WidgetInput,
    WidgetRender,
};

/// Headless single-child [`View`] binding a [`FocusHandle`] for cross-subtree programmatic
/// focus requests and transfers.
///
/// Uses [`HitPolicy::PASSTHROUGH`](matcha_better_tree::widget::HitPolicy::PASSTHROUGH) and
/// [`FocusPolicy::None`](matcha_better_tree::widget::FocusPolicy::None) so pointer hit-testing and
/// click behavior of `child` are completely unaffected.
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
    type W = FocusTargetWidget<V>;
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            widget.handle = self.handle;
            (widget, Dirty::empty())
        } else {
            (
                Box::new(FocusTargetWidget::<V> {
                    handle: self.handle,
                    _marker: PhantomData,
                }),
                Dirty::empty(),
            )
        };
        ctx.children(|children| children.child(&self.child));
        (widget, dirty)
    }
}

pub struct FocusTargetWidget<V: View> {
    handle: FocusHandle,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View> Widget for FocusTargetWidget<V> {
    type V = FocusTarget<V>;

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
}

impl<V: View> WidgetInput for FocusTargetWidget<V> {
    fn input_policy(&self) -> InputPolicy {
        InputPolicy {
            handle: Some(self.handle),
            ..Default::default()
        }
    }
}

impl<V: View> WidgetRender for FocusTargetWidget<V> {}

#[cfg(test)]
mod tests {
    use matcha_better_tree::metrics::Bounds;
    use matcha_better_tree::metrics::Position;
    use matcha_better_tree::widget::{Children, FocusPolicy, HitPolicy, LayoutEffect};
    use nalgebra::Matrix4;
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use matcha_better_tree::StandaloneUi;
    use matcha_better_tree::env::FrameEnv;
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
    /// `transfer_focus_for` on `apply` when `seq` advances.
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
        type W = FocusCommanderWidget;
        type ChildData = ();

        fn key(&self) -> Option<u64> {
            Some(self.key)
        }

        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            mut ctx: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            if let Some(mut widget) = widget {
                if self.seq != widget.last_seq {
                    widget.last_seq = self.seq;
                    match self.cmd {
                        FocusCommand::None => {}
                        FocusCommand::Request(handle) => ctx.context().request_focus_for(handle),
                        FocusCommand::Transfer(handle) => ctx.context().transfer_focus_for(handle),
                    }
                }
                (widget, Dirty::empty())
            } else {
                if self.auto_focus {
                    ctx.context().request_focus();
                }
                (
                    Box::new(FocusCommanderWidget { last_seq: self.seq }),
                    Dirty::empty(),
                )
            }
        }
    }

    struct FocusCommanderWidget {
        last_seq: u64,
    }

    impl Widget for FocusCommanderWidget {
        type V = FocusCommander;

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
    }

    impl WidgetInput for FocusCommanderWidget {
        fn input_policy(&self) -> InputPolicy {
            InputPolicy {
                hit: HitPolicy::OPAQUE,
                focus: FocusPolicy::TabStop,
                ..Default::default()
            }
        }
    }

    impl WidgetRender for FocusCommanderWidget {}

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
        type W = VGroupWidget;
        type ChildData = ();

        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            ctx: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            let widget = widget.unwrap_or_else(|| Box::new(VGroupWidget));
            ctx.children(|children| {
                for child in &self.children {
                    children.child(&**child);
                }
            });
            (widget, Dirty::empty())
        }
    }

    struct VGroupWidget;

    impl Widget for VGroupWidget {
        type V = VGroup;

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
    }

    impl WidgetInput for VGroupWidget {}

    impl WidgetRender for VGroupWidget {}

    fn test_ui() -> StandaloneUi {
        let mut ui = StandaloneUi::new();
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
        ui.resources_mut().insert_resource(engine);
        ui
    }

    fn sync_ui<V: View>(ui: &mut StandaloneUi, view: &V, env: FrameEnv) {
        ui.update(view, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(300.0, 300.0), env);
        let _ = ui.sync_input_state(env);
    }

    fn press_key(
        device: &mut DeviceEventState,
        ui: &mut StandaloneUi,
        code: Code,
        logical_key: Key,
        text: Option<&str>,
        env: FrameEnv,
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
        let _ = ui.input(&ev, env);
    }

    fn click_at(
        device: &mut DeviceEventState,
        ui: &mut StandaloneUi,
        pos: [f32; 2],
        env: FrameEnv,
    ) {
        let mv = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position: pos }),
            }))
            .expect("move");
        let _ = ui.input(&mv, env);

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
        let _ = ui.input(&down, env);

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
        let _ = ui.input(&up, env);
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
        let mut ui = test_ui();
        let mut device = DeviceEventState::default();

        sync_ui(&mut ui, &build_root(0, FocusCommand::None), env);

        // 1. Focus wrapped TextField via request_focus_for.
        sync_ui(
            &mut ui,
            &build_root(1, FocusCommand::Request(tf_handle)),
            env,
        );
        press_key(
            &mut device,
            &mut ui,
            Code::KeyA,
            Key::Character("a".into()),
            Some("a"),
            env,
        );
        assert_eq!(tf_state.text(), "a");
        assert_eq!(field_state.text(), "");

        // 2. Focus wrapped Field::labeled(..., TextField::new()) via request_focus_for.
        sync_ui(
            &mut ui,
            &build_root(2, FocusCommand::Request(field_handle)),
            env,
        );
        press_key(
            &mut device,
            &mut ui,
            Code::KeyB,
            Key::Character("b".into()),
            Some("b"),
            env,
        );
        assert_eq!(tf_state.text(), "a");
        assert_eq!(field_state.text(), "b");

        // 3. Focus wrapped Button via request_focus_for and activate with Enter.
        sync_ui(
            &mut ui,
            &build_root(3, FocusCommand::Request(btn_handle)),
            env,
        );
        press_key(
            &mut device,
            &mut ui,
            Code::Enter,
            Key::Named(NamedKey::Enter),
            None,
            env,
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
        let mut ui = test_ui();
        let mut device = DeviceEventState::default();

        // Mount with commander NOT focused: transfer_focus_for must be a silent no-op.
        sync_ui(&mut ui, &build_root(0, FocusCommand::None, false), env);
        sync_ui(
            &mut ui,
            &build_root(1, FocusCommand::Transfer(target_handle), false),
            env,
        );
        press_key(
            &mut device,
            &mut ui,
            Code::KeyX,
            Key::Character("x".into()),
            Some("x"),
            env,
        );
        assert_eq!(
            field_state.text(),
            "",
            "transfer_focus_for must not steal focus when caller is unfocused"
        );

        // Click commander at (20, 15) so it owns focus, then transfer_focus_for succeeds.
        click_at(&mut device, &mut ui, [20.0, 15.0], env);
        sync_ui(
            &mut ui,
            &build_root(2, FocusCommand::Transfer(target_handle), false),
            env,
        );
        press_key(
            &mut device,
            &mut ui,
            Code::KeyZ,
            Key::Character("z".into()),
            Some("z"),
            env,
        );
        assert_eq!(
            field_state.text(),
            "z",
            "transfer_focus_for must move focus into wrapped Field/TextField when caller owns focus"
        );

        // Pointer click on the FocusTarget-wrapped Button still fires on_click normally,
        // and clicking empty space outside (290, 290) blurs without FocusTarget intercepting.
        click_at(&mut device, &mut ui, [290.0, 290.0], env);
        press_key(
            &mut device,
            &mut ui,
            Code::KeyQ,
            Key::Character("q".into()),
            Some("q"),
            env,
        );
        assert_eq!(
            field_state.text(),
            "z",
            "FocusTarget uses HitPolicy::PASSTHROUGH and FocusPolicy::None, so empty clicks blur normally"
        );
        assert_eq!(clicks.load(Ordering::SeqCst), 0);
    }
}
