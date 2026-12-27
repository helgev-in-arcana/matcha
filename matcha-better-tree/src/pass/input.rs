//! Hit-testing, pointer/focus/IME state, declarative cursor resolution,
//! Tab navigation, and preview/bubble input dispatch.

mod focus;
mod pointer;
mod routing;

use matcha_window::event::device_event::{DeviceEvent, DeviceEventData};
use matcha_window::window::CursorIcon;

use focus::FocusState;
use pointer::{MouseAction, PointerState};

use crate::arena::Id as NodeId;
use crate::context::{Context, PendingFocusRequest};
use crate::env::FrameEnv;
use crate::provide::InheritedScope;
use crate::services::{PlatformState, SharedServices};
use crate::tree::Tree;
use crate::widget::input::InputEffect;
use crate::widget::lifecycle::Dirty;

/// The coordinate system and inherited values at the input root. Device events
/// use the presented geometry, but callbacks always see the event time.
#[derive(Clone)]
pub(crate) struct InputEnv {
    pub scale: f64,
    pub frame: FrameEnv,
    pub inherited: InheritedScope,
}

impl InputEnv {
    fn context<'a>(
        &self,
        platform: &'a PlatformState,
        services: &'a mut SharedServices,
    ) -> Context<'a> {
        Context::new(self.frame, Some(platform), services).with_inherited(self.inherited.clone())
    }
}

impl From<FrameEnv> for InputEnv {
    fn from(frame: FrameEnv) -> Self {
        Self {
            // Standalone hosts supply logical coordinates.
            scale: 1.0,
            frame,
            inherited: InheritedScope::empty(),
        }
    }
}

/// Retained pointer and focus state scoped per window (or per [standalone UI](crate::StandaloneUi)).
#[derive(Default)]
pub(crate) struct InputState {
    pointer: PointerState,
    focus: FocusState,
    pending_focus: Option<PendingFocusRequest>,
}

impl InputState {
    pub fn clear(&mut self) {
        self.pointer = PointerState::default();
        self.focus.clear();
        self.pending_focus = None;
    }

    /// Routing borrows the pending request slot. Cursor and IME queries use a
    /// fresh context without permission to change focus.
    fn routing_parts<'a>(
        &'a mut self,
        ctx: Context<'a>,
    ) -> (&'a mut PointerState, &'a mut FocusState, Context<'a>) {
        let ctx = ctx
            .with_focus_slot(&mut self.pending_focus)
            .with_focused_node(self.focus.logical_target());
        (&mut self.pointer, &mut self.focus, ctx)
    }

    pub fn widget_context<'a>(&'a mut self, ctx: Context<'a>) -> Context<'a> {
        let (_, _, ctx) = self.routing_parts(ctx);
        ctx
    }

    #[cfg(test)]
    pub fn focused_node(&self) -> Option<NodeId> {
        self.focus.logical_target()
    }
}

/// All callbacks in a pass share one input root and environment.
pub(crate) struct InputPass<'a> {
    pub tree: &'a mut Tree,
    pub root: Option<NodeId>,
    pub env: InputEnv,
    pub platform: &'a mut PlatformState,
    pub services: &'a mut SharedServices,
    pub state: &'a mut InputState,
}

impl InputPass<'_> {
    pub fn dispatch(mut self, event: &DeviceEvent) -> InputEffect {
        let Some(root) = self.root else {
            return InputEffect::default();
        };
        let tree = &mut *self.tree;
        let scaled;
        let event = if self.env.scale == 1.0 {
            event
        } else {
            scaled = crate::dpi::scale_device_event_to_logical(event, self.env.scale);
            &scaled
        };
        let ctx = self.env.context(self.platform, self.services);
        let (pointer, focus, mut ctx) = self.state.routing_parts(ctx);
        let result = match event.event() {
            DeviceEventData::MouseInput {
                event: subevent, ..
            } => {
                let result = if let Some(action) = MouseAction::classify(event, *subevent) {
                    let mut update = pointer.prune_and_validate(tree, root, &mut ctx);
                    update |= focus.sync(tree, root, &mut ctx);
                    let mut result =
                        pointer.handle_mouse(tree, root, action, &mut ctx, |tree, path, ctx| {
                            focus.focus_from_pointer_press(tree, root, path, ctx)
                        });
                    result.dirty |= update | focus.drain_pending(tree, root, &mut ctx);
                    pointer.clear_outside_position_if_idle();
                    result
                } else {
                    InputEffect::default()
                };
                self.update_cursor(root);
                result
            }
            DeviceEventData::Keyboard(key) => {
                focus.handle_keyboard(tree, root, event, Some(key), &mut ctx)
            }
            DeviceEventData::ModifiersChanged(_) => {
                focus.handle_keyboard(tree, root, event, None, &mut ctx)
            }
            DeviceEventData::Ime(ime) => focus.handle_ime(tree, root, event, ime, &mut ctx),
            _ => return InputEffect::default(),
        };
        self.update_ime(root);
        result
    }

    pub fn sync(mut self) -> Dirty {
        let Some(root) = self.root else {
            return Dirty::empty();
        };
        let ctx = self.env.context(self.platform, self.services);
        let (pointer, focus, mut ctx) = self.state.routing_parts(ctx);
        let mut update = pointer.prune_and_validate(self.tree, root, &mut ctx);
        update |= focus.sync(self.tree, root, &mut ctx);
        update |= pointer.sync_hover(self.tree, root, &mut ctx);
        update |= focus.drain_pending(self.tree, root, &mut ctx);
        pointer.clear_outside_position_if_idle();
        self.update_cursor(root);
        self.update_ime(root);
        update
    }

    pub fn window_focus(mut self, focused: bool) -> Dirty {
        let Some(root) = self.root else {
            self.state.focus.window_focused = focused;
            return Dirty::empty();
        };
        let ctx = self.env.context(self.platform, self.services);
        let (pointer, focus, mut ctx) = self.state.routing_parts(ctx);
        let update = if focused {
            focus.on_window_focus_gained(self.tree, root, &mut ctx)
        } else {
            let mut update = pointer.clear_on_window_focus_lost(self.tree, &mut ctx);
            update |= focus.on_window_focus_lost(self.tree, &mut ctx);
            update |= focus.drain_pending(self.tree, root, &mut ctx);
            self.platform.set_cursor_icon(CursorIcon::Default);
            update
        };
        self.update_ime(root);
        update
    }

    fn update_cursor(&mut self, root: NodeId) {
        let mut ctx = self.env.context(self.platform, self.services);
        let cursor = self.state.pointer.resolve_cursor(self.tree, root, &mut ctx);
        self.platform.set_cursor_icon(cursor);
    }

    fn update_ime(&mut self, root: NodeId) {
        let mut ctx = self.env.context(self.platform, self.services);
        let ime = self.state.focus.resolve_ime(self.tree, root, &mut ctx);
        self.platform.set_ime(ime);
    }
}

#[cfg(test)]
pub(crate) fn hit_test_for_test(
    tree: &Tree,
    id: NodeId,
    position: [f32; 2],
    ctx: &mut Context,
) -> Option<NodeId> {
    let ray = crate::widget::MouseRay::from_screen(position);
    routing::hit_test_path(tree, id, ray, ctx).last().copied()
}
