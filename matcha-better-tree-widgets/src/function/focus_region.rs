//! Headless focus-scoping wrapper ([`FocusRegion`]).
//!
//! `FocusRegion` attaches a [`FocusScope`] (Tab trapping and/or automatic focus restoration on
//! close) to any child [`View`] with zero layout, visual, or hit-testing overhead
//! ([`HitPolicy::PASSTHROUGH`](matcha_better_tree::widget::HitPolicy::PASSTHROUGH)).

use std::marker::PhantomData;

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Constraints, Measured};
use matcha_better_tree::widget::{
    Dirty, FocusPolicy, FocusScope, InputPolicy, MeasureChildren, TreeContext, View, Widget,
    WidgetInput, WidgetRender,
};

/// Headless single-child [`View`] declaring a [`FocusScope`] for its subtree.
///
/// Passes measurement constraints and layout bounds straight through to its child with
/// [`HitPolicy::PASSTHROUGH`](matcha_better_tree::widget::HitPolicy::PASSTHROUGH) and no drawing.
#[derive(Debug, Clone)]
pub struct FocusRegion<V: View> {
    child: V,
    scope: FocusScope,
    focus_policy: FocusPolicy,
    key: Option<u64>,
    label: Option<String>,
}

impl<V: View> FocusRegion<V> {
    /// Creates a `FocusRegion` wrapping `child` with the given [`FocusScope`].
    ///
    /// Defaults to [`FocusPolicy::None`] and
    /// [`HitPolicy::PASSTHROUGH`](matcha_better_tree::widget::HitPolicy::PASSTHROUGH).
    #[must_use]
    pub fn new(child: V, scope: FocusScope) -> Self {
        Self {
            child,
            scope,
            focus_policy: FocusPolicy::None,
            key: None,
            label: None,
        }
    }

    /// Creates a modal `FocusRegion` with [`FocusScope::MODAL`] (Tab trapping + focus restore).
    #[must_use]
    pub fn modal(child: V) -> Self {
        Self::new(child, FocusScope::MODAL)
    }

    /// Configures whether `Tab` / `Shift+Tab` traversal is trapped within this subtree.
    #[must_use]
    pub fn trap(mut self, trap: bool) -> Self {
        self.scope.trap = trap;
        self
    }

    /// Configures whether prior focus is saved on entry and restored when this region closes.
    #[must_use]
    pub fn restore_focus(mut self, restore_focus: bool) -> Self {
        self.scope.restore_focus = restore_focus;
        self
    }

    /// Sets the [`FocusPolicy`] reported by this region node (default [`FocusPolicy::None`]).
    #[must_use]
    pub fn focus_policy(mut self, focus_policy: FocusPolicy) -> Self {
        self.focus_policy = focus_policy;
        self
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

impl<V: View> View for FocusRegion<V> {
    type W = FocusRegionWidget<V>;
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            widget.scope = self.scope;
            widget.focus_policy = self.focus_policy;
            (widget, Dirty::empty())
        } else {
            (
                Box::new(FocusRegionWidget::<V> {
                    scope: self.scope,
                    focus_policy: self.focus_policy,
                    _marker: PhantomData,
                }),
                Dirty::empty(),
            )
        };
        ctx.children(|children| children.child(&self.child));
        (widget, dirty)
    }
}

pub struct FocusRegionWidget<V: View> {
    scope: FocusScope,
    focus_policy: FocusPolicy,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View> Widget for FocusRegionWidget<V> {
    type V = FocusRegion<V>;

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

impl<V: View> WidgetInput for FocusRegionWidget<V> {
    fn input_policy(&self) -> InputPolicy {
        InputPolicy {
            focus: self.focus_policy,
            scope: self.scope,
            ..Default::default()
        }
    }
}

impl<V: View> WidgetRender for FocusRegionWidget<V> {}

#[cfg(test)]
mod tests {
    use matcha_better_tree::metrics::Bounds;
    use matcha_better_tree::metrics::Position;
    use matcha_better_tree::widget::{Children, HitPolicy, LayoutEffect};
    use nalgebra::Matrix4;
    use std::sync::{Arc, Mutex};

    use matcha_better_tree::StandaloneUi;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::widget::{AnyView, Presence, WidgetEvent};
    use matcha_window::event::device_event::{
        Code, DeviceEvent, DeviceEventData, DeviceEventState, ElementState, Key, KeyInput,
        KeyboardState, Location, Modifiers, NamedKey,
    };

    use super::*;
    use crate::function::FunctionExt;

    #[derive(Debug, Clone)]
    struct FocusProbe {
        id: &'static str,
        key: u64,
        auto_focus: bool,
        log: Arc<Mutex<Vec<(&'static str, Presence)>>>,
    }

    impl FocusProbe {
        fn new(id: &'static str, key: u64, log: Arc<Mutex<Vec<(&'static str, Presence)>>>) -> Self {
            Self {
                id,
                key,
                auto_focus: false,
                log,
            }
        }

        fn auto_focus(mut self) -> Self {
            self.auto_focus = true;
            self
        }
    }

    impl View for FocusProbe {
        type W = FocusProbeWidget;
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
                widget.id = self.id;
                widget.log = Arc::clone(&self.log);
                (widget, Dirty::empty())
            } else {
                if self.auto_focus {
                    ctx.context().request_focus();
                }
                (
                    Box::new(FocusProbeWidget {
                        id: self.id,
                        log: Arc::clone(&self.log),
                    }),
                    Dirty::empty(),
                )
            }
        }
    }

    struct FocusProbeWidget {
        id: &'static str,
        log: Arc<Mutex<Vec<(&'static str, Presence)>>>,
    }

    impl Widget for FocusProbeWidget {
        type V = FocusProbe;

        fn measure(
            &self,
            _constraints: Constraints,
            _children: MeasureChildren<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> Measured {
            let size = Bounds::xy(80.0, 24.0);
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

    impl WidgetInput for FocusProbeWidget {
        fn input_policy(&self) -> InputPolicy {
            InputPolicy {
                hit: HitPolicy::OPAQUE,
                focus: FocusPolicy::TabStop,
                ..Default::default()
            }
        }

        fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
            if let WidgetEvent::FocusChanged { presence, .. } = event {
                self.log.lock().expect("log").push((self.id, presence));
            }
            Dirty::empty()
        }
    }

    impl WidgetRender for FocusProbeWidget {}

    struct Group {
        children: Vec<Box<dyn AnyView>>,
    }

    impl Group {
        fn new(children: Vec<Box<dyn AnyView>>) -> Self {
            Self { children }
        }
    }

    impl View for Group {
        type W = GroupWidget;
        type ChildData = ();

        fn apply(
            &self,
            widget: Option<Box<Self::W>>,
            ctx: TreeContext<'_>,
        ) -> (Box<Self::W>, Dirty) {
            let widget = widget.unwrap_or_else(|| Box::new(GroupWidget));
            ctx.children(|children| {
                for child in &self.children {
                    children.child(&**child);
                }
            });
            (widget, Dirty::empty())
        }
    }

    struct GroupWidget;

    impl Widget for GroupWidget {
        type V = Group;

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
                min: Bounds::xy(200.0, 100.0),
                preferred: Bounds::xy(200.0, 100.0),
                max: Bounds::xy(200.0, 100.0),
            }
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
    }

    impl WidgetInput for GroupWidget {}

    impl WidgetRender for GroupWidget {}

    fn sync_ui<V: View>(ui: &mut StandaloneUi, view: &V, env: FrameEnv) {
        ui.update(view, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(200.0, 100.0), env);
        let _ = ui.sync_input_state(env);
    }

    fn press_tab(device: &mut DeviceEventState, ui: &mut StandaloneUi, shift: bool, env: FrameEnv) {
        if shift {
            let mods = device
                .process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
                    Modifiers::SHIFT,
                )))
                .expect("shift");
            let _ = ui.input(&mods, env);
        }
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
                physical_key: Code::Tab,
                logical_key: Key::Named(NamedKey::Tab),
                text: None,
                location: Location::Standard,
                state: ElementState::Pressed(0),
                repeat: false,
                snapshot: KeyboardState::default(),
            })))
            .expect("tab");
        let _ = ui.input(&ev, env);
        if shift {
            let mods = device
                .process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
                    Modifiers::empty(),
                )))
                .expect("clear shift");
            let _ = ui.input(&mods, env);
        }
    }

    #[test]
    fn builders_metadata_and_passthrough_work() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let region = FocusRegion::modal(FocusProbe::new("a", 1, log))
            .trap(false)
            .restore_focus(true)
            .focus_policy(FocusPolicy::Focusable)
            .with_key(42)
            .with_label("modal-region");

        assert_eq!(View::key(&region), Some(42));
        assert_eq!(View::label(&region), Some("modal-region"));
        assert_eq!(region.scope, FocusScope::RESTORE);
        assert_eq!(region.focus_policy, FocusPolicy::Focusable);
        assert!(format!("{region:?}").contains("FocusRegion"));
    }

    #[test]
    fn focus_region_trap_contains_tab_and_shift_tab_within_subtree() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let outside = FocusProbe::new("outside", 1, Arc::clone(&log));
        let inner_a = FocusProbe::new("inner_a", 2, Arc::clone(&log)).auto_focus();
        let inner_b = FocusProbe::new("inner_b", 3, Arc::clone(&log));

        let region = Group::new(vec![Box::new(inner_a), Box::new(inner_b)])
            .focus_region(FocusScope::TRAP)
            .with_key(10);
        let root = Group::new(vec![Box::new(outside), Box::new(region)]);

        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();
        sync_ui(&mut ui, &root, env);

        // Initial auto_focus lands on inner_a.
        assert_eq!(*log.lock().expect("log"), vec![("inner_a", Presence::Direct)]);
        log.lock().expect("log").clear();

        let mut device = DeviceEventState::default();
        // Tab cycles inner_a -> inner_b -> inner_a without escaping to `outside`.
        press_tab(&mut device, &mut ui, false, env);
        assert_eq!(
            *log.lock().expect("log"),
            vec![("inner_a", Presence::None), ("inner_b", Presence::Direct)]
        );
        log.lock().expect("log").clear();

        press_tab(&mut device, &mut ui, false, env);
        assert_eq!(
            *log.lock().expect("log"),
            vec![("inner_b", Presence::None), ("inner_a", Presence::Direct)]
        );
        log.lock().expect("log").clear();

        // Shift+Tab wraps inner_a -> inner_b cleanly without escaping to `outside`.
        press_tab(&mut device, &mut ui, true, env);
        assert_eq!(
            *log.lock().expect("log"),
            vec![("inner_a", Presence::None), ("inner_b", Presence::Direct)]
        );
        log.lock().expect("log").clear();

        // Turning trap off allows Tab to traverse back out to `outside`.
        let root_untrapped = Group::new(vec![
            Box::new(FocusProbe::new("outside", 1, Arc::clone(&log))),
            Box::new(
                FocusRegion::new(
                    Group::new(vec![
                        Box::new(FocusProbe::new("inner_a", 2, Arc::clone(&log))),
                        Box::new(FocusProbe::new("inner_b", 3, Arc::clone(&log))),
                    ]),
                    FocusScope::NONE,
                )
                .with_key(10),
            ),
        ]);
        sync_ui(&mut ui, &root_untrapped, env);
        press_tab(&mut device, &mut ui, false, env);
        assert_eq!(
            *log.lock().expect("log"),
            vec![("inner_b", Presence::None), ("outside", Presence::Direct)]
        );
    }

    #[test]
    fn focus_region_restore_focus_restores_prior_target_on_unmount() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let env = FrameEnv::default();
        let mut ui = StandaloneUi::new();

        // Step 1: Outside trigger starts focused.
        let closed = Group::new(vec![Box::new(
            FocusProbe::new("trigger", 1, Arc::clone(&log)).auto_focus(),
        )]);
        sync_ui(&mut ui, &closed, env);
        assert_eq!(*log.lock().expect("log"), vec![("trigger", Presence::Direct)]);
        log.lock().expect("log").clear();

        // Step 2: Mount a modal FocusRegion whose child claims focus.
        let open = Group::new(vec![
            Box::new(FocusProbe::new("trigger", 1, Arc::clone(&log))),
            Box::new(
                FocusRegion::modal(FocusProbe::new("modal_btn", 2, Arc::clone(&log)).auto_focus())
                    .with_key(20),
            ),
        ]);
        sync_ui(&mut ui, &open, env);
        assert_eq!(
            *log.lock().expect("log"),
            vec![("trigger", Presence::None), ("modal_btn", Presence::Direct)]
        );
        log.lock().expect("log").clear();

        // Step 3: Unmount the FocusRegion -> core automatically restores focus to `trigger`.
        let closed_again = Group::new(vec![Box::new(FocusProbe::new(
            "trigger",
            1,
            Arc::clone(&log),
        ))]);
        sync_ui(&mut ui, &closed_again, env);
        assert_eq!(
            *log.lock().expect("log"),
            vec![("trigger", Presence::Direct)]
        );
    }
}
