//! Hit-testing, pointer/focus/IME state, declarative cursor resolution,
//! Tab navigation, and preview/bubble input dispatch.

mod focus;
mod pointer;
mod routing;

use matcha_window::event::device_event::{DeviceEvent, DeviceEventData};
use matcha_window::window::CursorIcon;

use focus::FocusState;
use pointer::PointerState;

use crate::arena::Id as NodeId;
use crate::context::{Context, PendingFocusRequest};
use crate::env::FrameEnv;
use crate::services::{PlatformState, Services, SharedServices};
use crate::tree::Tree;
use crate::widget::input::InputResult;
use crate::widget::lifecycle::UpdateResult;

/// Retained pointer and focus state scoped per window (or per standalone [`Services`]).
#[derive(Default)]
pub(crate) struct InputState {
    pointer: PointerState,
    focus: FocusState,
    pending_focus: Option<PendingFocusRequest>,
}

impl InputState {
    pub fn pending_focus_mut(&mut self) -> &mut Option<PendingFocusRequest> {
        &mut self.pending_focus
    }

    pub fn has_pending_focus(&self) -> bool {
        self.pending_focus.is_some()
    }
}

fn with_focus_context<R>(
    env: FrameEnv,
    platform: &PlatformState,
    services: &mut SharedServices,
    pending_focus: &mut Option<PendingFocusRequest>,
    f: impl FnOnce(&mut Context<'_>) -> R,
) -> R {
    let mut ctx = Context::new(env, Some(platform), services).with_focus_slot(pending_focus);
    f(&mut ctx)
}

/// Dispatch a device event (mouse, keyboard, modifiers, or IME) through the retained tree.
/// Layout must be current.
pub fn input(
    tree: &mut Tree,
    event: &DeviceEvent,
    env: FrameEnv,
    services: &mut Services,
) -> InputResult {
    let Some(root) = tree.root() else {
        return InputResult::default();
    };
    let (platform, shared, state) = services.input_parts_mut();
    input_subtree(tree, root, event, env, platform, shared, state)
}

/// Re-synchronize pointer hover, active, and capture state, validate and flush pending focus
/// requests, and resolve declarative cursor and IME state after layout or tree changes.
pub fn sync_input_state(tree: &mut Tree, env: FrameEnv, services: &mut Services) -> UpdateResult {
    let Some(root) = tree.root() else {
        return UpdateResult::empty();
    };
    let (platform, shared, state) = services.input_parts_mut();
    sync_input_state_subtree(tree, root, env, platform, shared, state)
}

/// Forcibly release all captures and reset hover/active/cursor state when the host window loses focus.
/// Logical focus target and reason are retained for restoration on [`window_focus_gained`].
pub fn window_focus_lost(tree: &mut Tree, env: FrameEnv, services: &mut Services) -> UpdateResult {
    let Some(root) = tree.root() else {
        return UpdateResult::empty();
    };
    let (platform, shared, state) = services.input_parts_mut();
    window_focus_lost_subtree(tree, root, env, platform, shared, state)
}

/// Restore retained logical focus when the host window regains focus.
pub fn window_focus_gained(
    tree: &mut Tree,
    env: FrameEnv,
    services: &mut Services,
) -> UpdateResult {
    let Some(root) = tree.root() else {
        return UpdateResult::empty();
    };
    let (platform, shared, state) = services.input_parts_mut();
    window_focus_gained_subtree(tree, root, env, platform, shared, state)
}

pub(crate) fn input_subtree(
    tree: &mut Tree,
    root: NodeId,
    event: &DeviceEvent,
    env: FrameEnv,
    platform: &mut PlatformState,
    services: &mut SharedServices,
    state: &mut InputState,
) -> InputResult {
    let InputState {
        pointer,
        focus,
        pending_focus,
    } = state;

    match event.event() {
        DeviceEventData::MouseInput {
            event: mouse_subevent,
            ..
        } => {
            let mouse_subevent = *mouse_subevent;
            let result = if PointerState::has_mouse_action(event, mouse_subevent) {
                with_focus_context(env, platform, services, pending_focus, |ctx| {
                    let mut pre_update = pointer.prune_and_validate(tree, root, ctx);
                    pre_update |= focus.validate(tree, root, ctx);
                    pre_update |= focus.drain_pending(tree, root, ctx);

                    let mut result = pointer.handle_mouse(
                        tree,
                        root,
                        event,
                        mouse_subevent,
                        ctx,
                        |tree, hit_path, ctx| focus.focus_from_pointer_press(tree, hit_path, ctx),
                    );
                    result.update |= pre_update;
                    result.update |= focus.drain_pending(tree, root, ctx);
                    pointer.clear_outside_position_if_idle();
                    result
                })
            } else {
                InputResult::default()
            };
            pointer.resolve_cursor(tree, root, env, platform, services);
            focus.resolve_ime(tree, root, env, platform, services);
            result
        }
        DeviceEventData::Keyboard(key_input) => {
            let result = with_focus_context(env, platform, services, pending_focus, |ctx| {
                focus.handle_keyboard(tree, root, event, Some(key_input), ctx)
            });
            focus.resolve_ime(tree, root, env, platform, services);
            result
        }
        DeviceEventData::ModifiersChanged(_) => {
            let result = with_focus_context(env, platform, services, pending_focus, |ctx| {
                focus.handle_keyboard(tree, root, event, None, ctx)
            });
            focus.resolve_ime(tree, root, env, platform, services);
            result
        }
        DeviceEventData::Ime(ime_event) => {
            let result = with_focus_context(env, platform, services, pending_focus, |ctx| {
                focus.handle_ime(tree, root, event, ime_event, ctx)
            });
            focus.resolve_ime(tree, root, env, platform, services);
            result
        }
        _ => InputResult::default(),
    }
}

pub(crate) fn sync_input_state_subtree(
    tree: &mut Tree,
    root: NodeId,
    env: FrameEnv,
    platform: &mut PlatformState,
    services: &mut SharedServices,
    state: &mut InputState,
) -> UpdateResult {
    let InputState {
        pointer,
        focus,
        pending_focus,
    } = state;

    let update = with_focus_context(env, platform, services, pending_focus, |ctx| {
        let mut update = pointer.prune_and_validate(tree, root, ctx);
        update |= focus.validate(tree, root, ctx);
        update |= focus.drain_pending(tree, root, ctx);
        update |= pointer.sync_hover(tree, root, ctx);
        update |= focus.drain_pending(tree, root, ctx);
        pointer.clear_outside_position_if_idle();
        update
    });
    pointer.resolve_cursor(tree, root, env, platform, services);
    focus.resolve_ime(tree, root, env, platform, services);
    update
}

pub(crate) fn window_focus_lost_subtree(
    tree: &mut Tree,
    root: NodeId,
    env: FrameEnv,
    platform: &mut PlatformState,
    services: &mut SharedServices,
    state: &mut InputState,
) -> UpdateResult {
    let InputState {
        pointer,
        focus,
        pending_focus,
    } = state;

    let update = with_focus_context(env, platform, services, pending_focus, |ctx| {
        let mut update = pointer.clear_on_window_focus_lost(tree, ctx);
        update |= focus.on_window_focus_lost(tree, ctx);
        update |= focus.drain_pending(tree, root, ctx);
        update
    });
    platform.set_cursor_icon(CursorIcon::Default);
    focus.resolve_ime(tree, root, env, platform, services);
    update
}

pub(crate) fn window_focus_gained_subtree(
    tree: &mut Tree,
    root: NodeId,
    env: FrameEnv,
    platform: &mut PlatformState,
    services: &mut SharedServices,
    state: &mut InputState,
) -> UpdateResult {
    let InputState {
        pointer: _,
        focus,
        pending_focus,
    } = state;

    let update = with_focus_context(env, platform, services, pending_focus, |ctx| {
        focus.on_window_focus_gained(tree, root, ctx)
    });
    focus.resolve_ime(tree, root, env, platform, services);
    update
}

#[cfg(test)]
pub(crate) fn hit_test_for_test(
    tree: &Tree,
    id: NodeId,
    point: crate::metrics::Point,
    ctx: &mut Context,
) -> Option<NodeId> {
    routing::hit_test(tree, id, point, ctx)
}
