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
use crate::services::{PlatformState, SharedServices};
use crate::tree::Tree;
use crate::widget::input::InputEffect;
use crate::widget::lifecycle::Dirty;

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

    // Without a root there are no widget notifications to dispatch.
    pub fn set_empty_window_focus(&mut self, focused: bool) {
        self.focus.window_focused = focused;
    }

    pub fn pending_focus_mut(&mut self) -> &mut Option<PendingFocusRequest> {
        &mut self.pending_focus
    }

    pub fn has_pending_focus(&self) -> bool {
        self.pending_focus.is_some()
    }

    pub fn focused_node(&self) -> Option<NodeId> {
        self.focus.logical_target()
    }
}

pub(crate) fn input_subtree(
    tree: &mut Tree,
    root: NodeId,
    event: &DeviceEvent,
    env: FrameEnv,
    platform: &mut PlatformState,
    services: &mut SharedServices,
    state: &mut InputState,
) -> InputEffect {
    let InputState {
        pointer,
        focus,
        pending_focus,
    } = state;

    let mut ctx = Context::new(env, Some(platform), services)
        .with_focus_slot(pending_focus)
        .with_focused_node(focus.logical_target());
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
            pointer.resolve_cursor(tree, root, env, platform, services);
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
    focus.resolve_ime(tree, root, env, platform, services);
    result
}

pub(crate) fn sync_input_state_subtree(
    tree: &mut Tree,
    root: NodeId,
    env: FrameEnv,
    platform: &mut PlatformState,
    services: &mut SharedServices,
    state: &mut InputState,
) -> Dirty {
    let focused = state.focus.logical_target();
    let mut ctx = Context::new(env, Some(platform), services)
        .with_focus_slot(&mut state.pending_focus)
        .with_focused_node(focused);
    let mut update = state.pointer.prune_and_validate(tree, root, &mut ctx);
    update |= state.focus.sync(tree, root, &mut ctx);
    update |= state.pointer.sync_hover(tree, root, &mut ctx);
    update |= state.focus.drain_pending(tree, root, &mut ctx);
    state.pointer.clear_outside_position_if_idle();
    state
        .pointer
        .resolve_cursor(tree, root, env, platform, services);
    state.focus.resolve_ime(tree, root, env, platform, services);
    update
}

pub(crate) fn window_focus_changed_subtree(
    tree: &mut Tree,
    root: NodeId,
    focused: bool,
    env: FrameEnv,
    platform: &mut PlatformState,
    services: &mut SharedServices,
    state: &mut InputState,
) -> Dirty {
    let focused_node = state.focus.logical_target();
    let mut ctx = Context::new(env, Some(platform), services)
        .with_focus_slot(&mut state.pending_focus)
        .with_focused_node(focused_node);
    let update = if focused {
        state.focus.on_window_focus_gained(tree, root, &mut ctx)
    } else {
        let mut update = state.pointer.clear_on_window_focus_lost(tree, &mut ctx);
        update |= state.focus.on_window_focus_lost(tree, &mut ctx);
        update |= state.focus.drain_pending(tree, root, &mut ctx);
        platform.set_cursor_icon(CursorIcon::Default);
        update
    };
    state.focus.resolve_ime(tree, root, env, platform, services);
    update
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
