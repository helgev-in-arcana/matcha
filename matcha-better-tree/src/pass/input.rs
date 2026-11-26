//! Hit-testing, pointer/focus/IME state, declarative cursor resolution,
//! Tab navigation, and preview/bubble input dispatch.

use std::cmp::Ordering;

use matcha_window::event::device_event::{
    DeviceEvent, DeviceEventData, ElementState, ImeEvent, Key, KeyInput, MouseInput,
    MouseLogicalButton, NamedKey,
};
use matcha_window::window::CursorIcon;
use nalgebra::{Matrix4, Vector4};
use smallvec::SmallVec;

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::FrameEnv;
use crate::metrics::{Bounds, Point};
use crate::services::{PlatformState, Services, SharedServices};
use crate::tree::Tree;
use crate::widget::{
    FocusPresence, FocusReason, InputPropagation, InputResult, PointerCapture, PointerPresence,
    UpdateResult, WidgetEvent,
};

/// Programmatic focus request recorded via [`Context::request_focus`] / [`Context::release_focus`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PendingFocusRequest {
    Request(NodeId),
    Release(NodeId),
}

/// Retained pointer and focus state scoped per window (or per standalone [`Services`]).
pub(crate) struct InputState {
    /// Last pointer position while inside the window (cleared on `MouseInput::Left` / focus loss).
    last_pointer_pos: Option<Point>,
    /// Last known pointer position retained across `MouseInput::Left` while capturing so
    /// cursor resolution during off-window drags still has local coordinates.
    last_known_pos: Option<Point>,
    /// Currently hovered path, ordered root -> target.
    hover_path: Vec<NodeId>,
    /// Currently active (pressed) path, ordered root -> target.
    active_path: Vec<NodeId>,
    /// Logical buttons currently pressed.
    pressed_buttons: SmallVec<[MouseLogicalButton; 4]>,
    /// Exclusive capture holder, if any.
    exclusive_capture: Option<NodeId>,
    /// Shared capture holders (unique set).
    shared_captures: Vec<NodeId>,
    /// Whether the host window currently has OS focus.
    window_focused: bool,
    /// Logical focus target retained across window focus loss.
    focus_target: Option<NodeId>,
    /// Currently notified focus path, ordered root -> target (empty while `!window_focused`).
    focus_path: Vec<NodeId>,
    /// Last known root -> target chain for `focus_target`, preserved across `!window_focused`
    /// so parent fallback still works if `focus_target` disappears while unfocused.
    logical_focus_path: Vec<NodeId>,
    /// Reason associated with the current logical focus.
    focus_reason: FocusReason,
    /// Whether an active IME composition is currently in progress.
    is_composing: bool,
    /// Deferred programmatic focus request from `update`/`poll`/`input`/`notify` (last wins).
    pending_focus: Option<PendingFocusRequest>,
}

impl Default for InputState {
    fn default() -> Self {
        Self {
            last_pointer_pos: None,
            last_known_pos: None,
            hover_path: Vec::new(),
            active_path: Vec::new(),
            pressed_buttons: SmallVec::new(),
            exclusive_capture: None,
            shared_captures: Vec::new(),
            window_focused: true,
            focus_target: None,
            focus_path: Vec::new(),
            logical_focus_path: Vec::new(),
            focus_reason: FocusReason::Programmatic,
            is_composing: false,
            pending_focus: None,
        }
    }
}

impl InputState {
    pub(crate) fn pending_focus_mut(&mut self) -> &mut Option<PendingFocusRequest> {
        &mut self.pending_focus
    }

    pub(crate) fn has_pending_focus(&self) -> bool {
        self.pending_focus.is_some()
    }

    fn has_captures(&self) -> bool {
        self.exclusive_capture.is_some() || !self.shared_captures.is_empty()
    }

    fn add_shared_capture(&mut self, id: NodeId) {
        if !self.shared_captures.contains(&id) {
            self.shared_captures.push(id);
        }
    }

    fn remove_shared_capture(&mut self, id: NodeId) {
        self.shared_captures.retain(|&existing| existing != id);
    }

    fn record_button_pressed(&mut self, button: MouseLogicalButton) {
        if !self.pressed_buttons.contains(&button) {
            self.pressed_buttons.push(button);
        }
    }

    fn record_button_released(&mut self, button: MouseLogicalButton) -> bool {
        self.pressed_buttons.retain(|existing| *existing != button);
        self.pressed_buttons.is_empty()
    }

    fn clear_known_pos_if_idle(&mut self) {
        if self.last_pointer_pos.is_none() && !self.has_captures() {
            self.last_known_pos = None;
        }
    }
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

/// Re-synchronize pointer hover, active, capture, and cursor state after layout or tree updates.
pub fn sync_pointer(tree: &mut Tree, env: FrameEnv, services: &mut Services) -> UpdateResult {
    let Some(root) = tree.root() else {
        return UpdateResult::empty();
    };
    let (platform, shared, state) = services.input_parts_mut();
    sync_pointer_subtree(tree, root, env, platform, shared, state)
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
    match event.event() {
        DeviceEventData::MouseInput {
            event: mouse_subevent,
            ..
        } => input_mouse_subtree(tree, root, event, *mouse_subevent, env, platform, services, state),
        DeviceEventData::Keyboard(key_input) => {
            input_keyboard_subtree(tree, root, event, Some(key_input), env, platform, services, state)
        }
        DeviceEventData::ModifiersChanged(_) => {
            input_keyboard_subtree(tree, root, event, None, env, platform, services, state)
        }
        DeviceEventData::Ime(ime_event) => {
            input_ime_subtree(tree, root, event, ime_event, env, platform, services, state)
        }
        _ => InputResult::default(),
    }
}

#[allow(clippy::too_many_arguments)]
fn input_keyboard_subtree(
    tree: &mut Tree,
    root: NodeId,
    event: &DeviceEvent,
    key_input: Option<&KeyInput>,
    env: FrameEnv,
    platform: &mut PlatformState,
    services: &mut SharedServices,
    state: &mut InputState,
) -> InputResult {
    let mut result = InputResult::default();
    let mut pending_focus = state.pending_focus.take();
    {
        let mut ctx = Context::new(env, Some(platform), services)
            .with_focus_slot(Some(&mut pending_focus));
        result.update |= validate_focus(tree, root, state, &mut ctx);
        result.update |= drain_pending_focus(tree, root, state, &mut ctx);

        if state.window_focused {
            let suppressed = key_input
                .is_some_and(|key| should_suppress_key_during_composition(state.is_composing, key));
            if !suppressed {
                let target_path = if state.focus_path.is_empty() {
                    vec![root]
                } else {
                    state.focus_path.clone()
                };
                let dispatched = dispatch_normal_path(tree, &target_path, event, &mut ctx);
                result.update |= dispatched.result.update;
                result.propagation = dispatched.result.propagation;
                result.update |= drain_pending_focus(tree, root, state, &mut ctx);

                if dispatched.result.propagation == InputPropagation::Continue
                    && !state.is_composing
                    && let Some(backward) = key_input.and_then(tab_direction)
                {
                    let stops = collect_tab_stops(tree, root);
                    if let Some(next_id) = next_tab_stop(&stops, state.focus_target, backward)
                        && let Some(path) = ancestor_path(tree, root, next_id)
                    {
                        result.update |= set_focus_target(
                            tree,
                            state,
                            Some((next_id, path)),
                            FocusReason::Keyboard,
                            &mut ctx,
                        );
                        result.update |= drain_pending_focus(tree, root, state, &mut ctx);
                    }
                }
            }
        }
    }
    state.pending_focus = pending_focus;
    resolve_ime(tree, root, state, env, platform, services);
    result
}

#[allow(clippy::too_many_arguments)]
fn input_ime_subtree(
    tree: &mut Tree,
    root: NodeId,
    event: &DeviceEvent,
    ime_event: &ImeEvent,
    env: FrameEnv,
    platform: &mut PlatformState,
    services: &mut SharedServices,
    state: &mut InputState,
) -> InputResult {
    let mut result = InputResult::default();
    let mut pending_focus = state.pending_focus.take();
    {
        let mut ctx = Context::new(env, Some(platform), services)
            .with_focus_slot(Some(&mut pending_focus));
        result.update |= validate_focus(tree, root, state, &mut ctx);
        result.update |= drain_pending_focus(tree, root, state, &mut ctx);

        if state.window_focused
            && let Some(focus_id) = state.focus_target
        {
            match ime_event {
                ImeEvent::Preedit { text, .. } => state.is_composing = !text.is_empty(),
                ImeEvent::Commit { .. } | ImeEvent::Disabled => state.is_composing = false,
                ImeEvent::Enabled => {}
            }
            if let Some(response) = deliver_direct(tree, root, focus_id, event, &mut ctx) {
                result.update |= response.update;
                result.propagation = response.propagation;
            }
            result.update |= drain_pending_focus(tree, root, state, &mut ctx);
        }
    }
    state.pending_focus = pending_focus;
    resolve_ime(tree, root, state, env, platform, services);
    result
}

#[allow(clippy::too_many_arguments)]
fn input_mouse_subtree(
    tree: &mut Tree,
    root: NodeId,
    event: &DeviceEvent,
    mouse_subevent: Option<MouseInput>,
    env: FrameEnv,
    platform: &mut PlatformState,
    services: &mut SharedServices,
    state: &mut InputState,
) -> InputResult {

    // MouseInput::Left leaves the viewport: clear hover (unless exclusive capture holds),
    // keep active captures for off-window drags, and refresh cursor.
    if matches!(mouse_subevent, Some(MouseInput::Left)) {
        let mut pending_focus = state.pending_focus.take();
        let update = {
            let mut ctx = Context::new(env, Some(platform), services)
                .with_focus_slot(Some(&mut pending_focus));
            let mut update = prune_captures_and_active(tree, root, state, &mut ctx);
            update |= validate_focus(tree, root, state, &mut ctx);
            update |= drain_pending_focus(tree, root, state, &mut ctx);
            state.last_pointer_pos = None;
            if state.exclusive_capture.is_none() {
                update |= sync_hover_path(tree, state, Vec::new(), &mut ctx);
            }
            update |= drain_pending_focus(tree, root, state, &mut ctx);
            state.clear_known_pos_if_idle();
            update
        };
        state.pending_focus = pending_focus;
        resolve_cursor(tree, root, state, env, platform, services);
        resolve_ime(tree, root, state, env, platform, services);
        return InputResult {
            update,
            propagation: InputPropagation::Continue,
            capture: PointerCapture::None,
        };
    }

    let Some([x, y]) = event.mouse_position() else {
        resolve_cursor(tree, root, state, env, platform, services);
        resolve_ime(tree, root, state, env, platform, services);
        return InputResult::default();
    };
    let root_point = Point { x, y, z: 0.0 };

    // Scroll always routes through the normal hit-test path and never consumes/updates capture leases.
    if matches!(
        mouse_subevent,
        Some(MouseInput::Scroll { .. } | MouseInput::ScrollRaw { .. })
    ) {
        let mut result = InputResult::default();
        let mut pending_focus = state.pending_focus.take();
        {
            let mut ctx = Context::new(env, Some(platform), services)
                .with_focus_slot(Some(&mut pending_focus));
            result.update |= prune_captures_and_active(tree, root, state, &mut ctx);
            result.update |= validate_focus(tree, root, state, &mut ctx);
            result.update |= drain_pending_focus(tree, root, state, &mut ctx);
            if let Some(target) = hit_test(tree, root, root_point, &mut ctx) {
                let ids = ancestor_path(tree, root, target).unwrap_or_default();
                let dispatched = dispatch_normal_path(tree, &ids, event, &mut ctx);
                result.update |= dispatched.result.update;
                result.propagation = dispatched.result.propagation;
            }
            result.update |= drain_pending_focus(tree, root, state, &mut ctx);
        }
        state.pending_focus = pending_focus;
        resolve_cursor(tree, root, state, env, platform, services);
        resolve_ime(tree, root, state, env, platform, services);
        return result;
    }

    state.last_pointer_pos = Some(root_point);
    state.last_known_pos = Some(root_point);

    let pressed_button = match mouse_subevent {
        Some(MouseInput::Click {
            click_state: ElementState::Pressed(_),
            button,
        }) => Some(button),
        _ => None,
    };
    let released_button = match mouse_subevent {
        Some(MouseInput::Click {
            click_state: ElementState::Released(_),
            button,
        }) => Some(button),
        _ => None,
    };

    let mut result = InputResult::default();
    let mut pending_focus = state.pending_focus.take();
    {
        let mut ctx = Context::new(env, Some(platform), services)
            .with_focus_slot(Some(&mut pending_focus));
        result.update |= prune_captures_and_active(tree, root, state, &mut ctx);
        result.update |= validate_focus(tree, root, state, &mut ctx);
        result.update |= drain_pending_focus(tree, root, state, &mut ctx);

        if let Some(cap_id) = state.exclusive_capture {
            // Exclusive capture: bypass normal hit-test and hover updates for other widgets.
            if let Some(button) = pressed_button {
                state.record_button_pressed(button);
                if state.active_path.is_empty()
                    && let Some(path) = ancestor_path(tree, root, cap_id)
                {
                    result.update |= sync_active_path(tree, state, path, &mut ctx);
                }
            }
            if let Some(response) = deliver_direct(tree, root, cap_id, event, &mut ctx) {
                result.update |= response.update;
                match response.capture {
                    PointerCapture::Exclusive => {}
                    PointerCapture::Shared => {
                        state.exclusive_capture = None;
                        state.add_shared_capture(cap_id);
                    }
                    PointerCapture::None => {
                        state.exclusive_capture = None;
                    }
                }
            }
            if state.exclusive_capture.is_none() {
                let hit_path = hit_test(tree, root, root_point, &mut ctx)
                    .and_then(|target| ancestor_path(tree, root, target))
                    .unwrap_or_default();
                result.update |= sync_hover_path(tree, state, hit_path, &mut ctx);
            }
            if let Some(button) = released_button
                && state.record_button_released(button)
            {
                result.update |= sync_active_path(tree, state, Vec::new(), &mut ctx);
            }
        } else {
            // Normal dispatch (optionally accompanied by Shared captures).
            let hit_path = hit_test(tree, root, root_point, &mut ctx)
                .and_then(|target| ancestor_path(tree, root, target))
                .unwrap_or_default();

            result.update |= sync_hover_path(tree, state, hit_path.clone(), &mut ctx);

            if let Some(button) = pressed_button {
                state.record_button_pressed(button);
                if state.active_path.is_empty() && !hit_path.is_empty() {
                    result.update |= sync_active_path(tree, state, hit_path.clone(), &mut ctx);
                }
                // Auto-focus deepest focusable node along hit path on primary press
                // (or clear on miss) before preview_input/input dispatch.
                if button == MouseLogicalButton::Primary {
                    let focus_target = deepest_focusable_in_path(tree, &hit_path);
                    result.update |= set_focus_target(
                        tree,
                        state,
                        focus_target,
                        FocusReason::Pointer,
                        &mut ctx,
                    );
                }
            }

            let mut shared_before = state.shared_captures.clone();
            sort_reverse_paint_order(tree, root, &mut shared_before);

            let dispatched = if hit_path.is_empty() {
                NormalDispatch::default()
            } else {
                dispatch_normal_path(tree, &hit_path, event, &mut ctx)
            };
            result.update |= dispatched.result.update;
            result.propagation = dispatched.result.propagation;

            let (shared_update, shared_responses) = dispatch_undelivered_shared_captures(
                tree,
                root,
                &shared_before,
                &dispatched.delivered_input,
                event,
                &mut ctx,
            );
            result.update |= shared_update;

            // Combine capture responses without duplicates: normal `input()` (deepest-first),
            // then direct `Shared` `input()` responses, then preview-only fallback for nodes
            // whose `input()` did not run on this event.
            let mut capture_responses = dispatched.input_captures;
            capture_responses.extend(shared_responses);
            for (id, capture) in dispatched.preview_captures.into_iter().rev() {
                if !capture_responses.iter().any(|&(seen, _)| seen == id) {
                    capture_responses.push((id, capture));
                }
            }
            result.update |=
                apply_capture_updates(tree, state, &shared_before, &capture_responses, &mut ctx);

            if let Some(button) = released_button
                && state.record_button_released(button)
            {
                result.update |= sync_active_path(tree, state, Vec::new(), &mut ctx);
            }
        }
        result.update |= drain_pending_focus(tree, root, state, &mut ctx);
        state.clear_known_pos_if_idle();
    }
    state.pending_focus = pending_focus;

    resolve_cursor(tree, root, state, env, platform, services);
    resolve_ime(tree, root, state, env, platform, services);
    result
}

pub(crate) fn sync_pointer_subtree(
    tree: &mut Tree,
    root: NodeId,
    env: FrameEnv,
    platform: &mut PlatformState,
    services: &mut SharedServices,
    state: &mut InputState,
) -> UpdateResult {
    let mut pending_focus = state.pending_focus.take();
    let update = {
        let mut ctx = Context::new(env, Some(platform), services)
            .with_focus_slot(Some(&mut pending_focus));
        let mut update = prune_captures_and_active(tree, root, state, &mut ctx);
        update |= validate_focus(tree, root, state, &mut ctx);
        update |= drain_pending_focus(tree, root, state, &mut ctx);
        if state.exclusive_capture.is_none() {
            let hit_path = state
                .last_pointer_pos
                .and_then(|pos| hit_test(tree, root, pos, &mut ctx))
                .and_then(|target| ancestor_path(tree, root, target))
                .unwrap_or_default();
            update |= sync_hover_path(tree, state, hit_path, &mut ctx);
        } else {
            update |= prune_hover_path(tree, root, state, &mut ctx);
        }
        update |= drain_pending_focus(tree, root, state, &mut ctx);
        state.clear_known_pos_if_idle();
        update
    };
    state.pending_focus = pending_focus;
    resolve_cursor(tree, root, state, env, platform, services);
    resolve_ime(tree, root, state, env, platform, services);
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
    let mut pending_focus = state.pending_focus.take();
    let update = {
        let mut ctx = Context::new(env, Some(platform), services)
            .with_focus_slot(Some(&mut pending_focus));
        let mut update = UpdateResult::empty();

        if let Some(cap_id) = state.exclusive_capture.take() {
            update |= notify_if_present(tree, cap_id, WidgetEvent::CaptureLost, &mut ctx);
        }
        for cap_id in state.shared_captures.drain(..) {
            update |= notify_if_present(tree, cap_id, WidgetEvent::CaptureLost, &mut ctx);
        }

        state.pressed_buttons.clear();
        update |= sync_active_path(tree, state, Vec::new(), &mut ctx);
        update |= sync_hover_path(tree, state, Vec::new(), &mut ctx);
        state.last_pointer_pos = None;
        state.last_known_pos = None;

        // Retain logical focus_target, logical_focus_path, and focus_reason for Focus(true),
        // while clearing active focus_path and notifying FocusChanged(None).
        state.window_focused = false;
        state.is_composing = false;
        update |= sync_focus_path(tree, state, Vec::new(), FocusReason::Programmatic, &mut ctx);
        update |= drain_pending_focus(tree, root, state, &mut ctx);
        update
    };
    state.pending_focus = pending_focus;
    platform.set_cursor_icon(CursorIcon::Default);
    resolve_ime(tree, root, state, env, platform, services);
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
    let mut pending_focus = state.pending_focus.take();
    let update = {
        let mut ctx = Context::new(env, Some(platform), services)
            .with_focus_slot(Some(&mut pending_focus));
        state.window_focused = true;
        let preserved_reason = state.focus_reason;
        let resolved =
            resolve_surviving_focus(tree, root, state.focus_target, &state.logical_focus_path);
        let mut update = set_focus_target(tree, state, resolved, preserved_reason, &mut ctx);
        update |= drain_pending_focus(tree, root, state, &mut ctx);
        update
    };
    state.pending_focus = pending_focus;
    resolve_ime(tree, root, state, env, platform, services);
    update
}

// ----------------------------------------------------------------------------
// Stage 1: Tree queries, pruning, and hover/active state diffing
// ----------------------------------------------------------------------------

fn is_live_active_in_subtree(tree: &Tree, root: NodeId, id: NodeId) -> bool {
    let mut current = Some(id);
    while let Some(node_id) = current {
        let Some(node) = tree.node_ref(node_id) else {
            return false;
        };
        if !node.is_active() || node.is_window() {
            return false;
        }
        if node_id == root {
            return true;
        }
        current = node.parent();
    }
    false
}

fn ancestor_path(tree: &Tree, root: NodeId, target: NodeId) -> Option<Vec<NodeId>> {
    let mut ids = Vec::new();
    let mut current = Some(target);
    while let Some(id) = current {
        let node = tree.node_ref(id)?;
        ids.push(id);
        if id == root {
            ids.reverse();
            return Some(ids);
        }
        current = node.parent();
    }
    None
}

fn presence_in_path(path: &[NodeId], id: NodeId) -> PointerPresence {
    if path.last() == Some(&id) {
        PointerPresence::Direct
    } else if path.contains(&id) {
        PointerPresence::Descendant
    } else {
        PointerPresence::None
    }
}

fn focus_presence_in_path(path: &[NodeId], id: NodeId) -> FocusPresence {
    if path.last() == Some(&id) {
        FocusPresence::Direct
    } else if path.contains(&id) {
        FocusPresence::Descendant
    } else {
        FocusPresence::None
    }
}

fn is_valid_focus_target(tree: &Tree, root: NodeId, id: NodeId) -> bool {
    is_live_active_in_subtree(tree, root, id)
        && tree
            .node_ref(id)
            .is_some_and(|node| node.body().focus_policy().is_focusable())
}

/// Validate `focus_target` and, if it is gone or no longer focusable, fall back to the
/// deepest surviving `Active` focusable ancestor from the previously stored focus path.
///
/// Isolated as a single function so focus-loss fallback policy can be swapped later
/// without touching other layers.
fn resolve_surviving_focus(
    tree: &Tree,
    root: NodeId,
    focus_target: Option<NodeId>,
    previous_focus_path: &[NodeId],
) -> Option<(NodeId, Vec<NodeId>)> {
    if let Some(target) = focus_target
        && is_valid_focus_target(tree, root, target)
        && let Some(path) = ancestor_path(tree, root, target)
    {
        return Some((target, path));
    }

    for &ancestor in previous_focus_path.iter().rev() {
        if Some(ancestor) == focus_target {
            continue;
        }
        if is_valid_focus_target(tree, root, ancestor)
            && let Some(path) = ancestor_path(tree, root, ancestor)
        {
            return Some((ancestor, path));
        }
    }

    None
}

fn deepest_focusable_in_path(tree: &Tree, hit_path: &[NodeId]) -> Option<(NodeId, Vec<NodeId>)> {
    for (idx, &id) in hit_path.iter().enumerate().rev() {
        if tree
            .node_ref(id)
            .is_some_and(|node| node.body().focus_policy().is_focusable())
        {
            return Some((id, hit_path[..=idx].to_vec()));
        }
    }
    None
}

fn notify_if_present(
    tree: &mut Tree,
    id: NodeId,
    event: WidgetEvent,
    ctx: &mut Context,
) -> UpdateResult {
    let Some(node) = tree.node_ref_mut(id) else {
        return UpdateResult::empty();
    };
    let mut node_ctx = ctx.for_focus_node(id);
    let flags = node.body_mut().notify(event, &mut node_ctx);
    if !flags.is_empty() {
        tree.invalidate_node(id, flags);
    }
    flags
}

fn diff_and_notify_focus_path(
    tree: &mut Tree,
    old_path: &[NodeId],
    new_path: &[NodeId],
    reason: FocusReason,
    ctx: &mut Context,
) -> UpdateResult {
    let mut update = UpdateResult::empty();
    for &id in old_path.iter().rev() {
        let old = focus_presence_in_path(old_path, id);
        let new = focus_presence_in_path(new_path, id);
        if new != old && new == FocusPresence::None {
            update |= notify_if_present(
                tree,
                id,
                WidgetEvent::FocusChanged {
                    presence: FocusPresence::None,
                    reason,
                },
                ctx,
            );
        }
    }
    for &id in new_path {
        let old = focus_presence_in_path(old_path, id);
        let new = focus_presence_in_path(new_path, id);
        if new != old {
            update |= notify_if_present(
                tree,
                id,
                WidgetEvent::FocusChanged {
                    presence: new,
                    reason,
                },
                ctx,
            );
        }
    }
    update
}

fn sync_focus_path(
    tree: &mut Tree,
    state: &mut InputState,
    new_path: Vec<NodeId>,
    reason: FocusReason,
    ctx: &mut Context,
) -> UpdateResult {
    let old_path = std::mem::replace(&mut state.focus_path, new_path);
    diff_and_notify_focus_path(tree, &old_path, &state.focus_path, reason, ctx)
}

fn set_focus_target(
    tree: &mut Tree,
    state: &mut InputState,
    target: Option<(NodeId, Vec<NodeId>)>,
    reason: FocusReason,
    ctx: &mut Context,
) -> UpdateResult {
    let (new_target, new_logical_path) = match target {
        Some((id, path)) => (Some(id), path),
        None => (None, Vec::new()),
    };
    if new_target != state.focus_target {
        state.is_composing = false;
    }
    state.focus_target = new_target;
    state.logical_focus_path = new_logical_path;
    state.focus_reason = reason;
    if state.window_focused {
        let active_path = state.logical_focus_path.clone();
        sync_focus_path(tree, state, active_path, reason, ctx)
    } else {
        UpdateResult::empty()
    }
}

// ----------------------------------------------------------------------------
// Keyboard composition guard & Tab-stop traversal
// ----------------------------------------------------------------------------

/// While an IME composition is active, suppress `KeyDown` (`Pressed` / `LongPressed`)
/// dispatch and Tab navigation while still allowing `KeyUp` (`Released`) and
/// `ModifiersChanged` through.
fn should_suppress_key_during_composition(is_composing: bool, key_input: &KeyInput) -> bool {
    is_composing && matches!(key_input.state, ElementState::Pressed(_) | ElementState::LongPressed(_))
}

/// Returns `Some(backward)` when `key_input` is an unmodified (or Shift-only) Tab press.
fn tab_direction(key_input: &KeyInput) -> Option<bool> {
    if !matches!(key_input.state, ElementState::Pressed(_)) {
        return None;
    }
    if key_input.logical_key != Key::Named(NamedKey::Tab) {
        return None;
    }
    if key_input.ctrl_held() || key_input.alt_held() || key_input.super_held() {
        return None;
    }
    Some(key_input.shift_held())
}

/// Collect active Tab stops in declaration order (depth-first pre-order), skipping
/// non-active and nested window subtrees.
fn collect_tab_stops(tree: &Tree, root: NodeId) -> Vec<NodeId> {
    fn visit(tree: &Tree, id: NodeId, out: &mut Vec<NodeId>) {
        let Some(node) = tree.node_ref(id) else {
            return;
        };
        if !node.is_active() || node.is_window() {
            return;
        }
        if node.body().focus_policy().is_tab_stop() {
            out.push(id);
        }
        for child in node.child_ids() {
            visit(tree, child, out);
        }
    }

    let mut stops = Vec::new();
    visit(tree, root, &mut stops);
    stops
}

/// Select the next (or previous, when `backward` is true) Tab stop with cyclic wrap.
/// When `current_focus` is empty or not in `stops`, picks the first stop on forward Tab
/// and the last stop on Shift+Tab.
fn next_tab_stop(stops: &[NodeId], current_focus: Option<NodeId>, backward: bool) -> Option<NodeId> {
    if stops.is_empty() {
        return None;
    }
    if let Some(current) = current_focus
        && let Some(pos) = stops.iter().position(|&id| id == current)
    {
        let next = if backward {
            (pos + stops.len() - 1) % stops.len()
        } else {
            (pos + 1) % stops.len()
        };
        return Some(stops[next]);
    }
    if backward {
        stops.last().copied()
    } else {
        stops.first().copied()
    }
}

fn validate_focus(
    tree: &mut Tree,
    root: NodeId,
    state: &mut InputState,
    ctx: &mut Context,
) -> UpdateResult {
    if state.focus_target.is_none() && state.focus_path.is_empty() {
        return UpdateResult::empty();
    }
    let previous_target = state.focus_target;
    let resolved = resolve_surviving_focus(
        tree,
        root,
        state.focus_target,
        &state.logical_focus_path,
    );
    let resolved_target = resolved.as_ref().map(|(id, _)| *id);
    let reason = if resolved_target == previous_target {
        state.focus_reason
    } else {
        FocusReason::Programmatic
    };
    set_focus_target(tree, state, resolved, reason, ctx)
}

fn apply_focus_request(
    tree: &mut Tree,
    root: NodeId,
    state: &mut InputState,
    request: PendingFocusRequest,
    ctx: &mut Context,
) -> UpdateResult {
    match request {
        PendingFocusRequest::Request(node_id) => {
            if is_valid_focus_target(tree, root, node_id)
                && let Some(path) = ancestor_path(tree, root, node_id)
            {
                set_focus_target(
                    tree,
                    state,
                    Some((node_id, path)),
                    FocusReason::Programmatic,
                    ctx,
                )
            } else {
                UpdateResult::empty()
            }
        }
        PendingFocusRequest::Release(node_id) => {
            if state.focus_target == Some(node_id) {
                set_focus_target(tree, state, None, FocusReason::Programmatic, ctx)
            } else {
                UpdateResult::empty()
            }
        }
    }
}

fn drain_pending_focus(
    tree: &mut Tree,
    root: NodeId,
    state: &mut InputState,
    ctx: &mut Context,
) -> UpdateResult {
    const MAX_FOCUS_STEPS: usize = 8;
    let mut update = UpdateResult::empty();
    for _ in 0..MAX_FOCUS_STEPS {
        let Some(request) = ctx.take_pending_focus() else {
            break;
        };
        update |= apply_focus_request(tree, root, state, request, ctx);
    }
    update
}

fn diff_and_notify_path(
    tree: &mut Tree,
    old_path: &[NodeId],
    new_path: &[NodeId],
    make_event: impl Fn(PointerPresence) -> WidgetEvent,
    ctx: &mut Context,
) -> UpdateResult {
    let mut update = UpdateResult::empty();
    // Notify leaving nodes first (leaf -> root).
    for &id in old_path.iter().rev() {
        let old = presence_in_path(old_path, id);
        let new = presence_in_path(new_path, id);
        if new != old && new == PointerPresence::None {
            update |= notify_if_present(tree, id, make_event(PointerPresence::None), ctx);
        }
    }
    // Notify entering or presence-changing nodes (root -> leaf).
    for &id in new_path {
        let old = presence_in_path(old_path, id);
        let new = presence_in_path(new_path, id);
        if new != old {
            update |= notify_if_present(tree, id, make_event(new), ctx);
        }
    }
    update
}

fn sync_hover_path(
    tree: &mut Tree,
    state: &mut InputState,
    new_path: Vec<NodeId>,
    ctx: &mut Context,
) -> UpdateResult {
    let old_path = std::mem::replace(&mut state.hover_path, new_path);
    diff_and_notify_path(
        tree,
        &old_path,
        &state.hover_path,
        WidgetEvent::HoverChanged,
        ctx,
    )
}

fn sync_active_path(
    tree: &mut Tree,
    state: &mut InputState,
    new_path: Vec<NodeId>,
    ctx: &mut Context,
) -> UpdateResult {
    let old_path = std::mem::replace(&mut state.active_path, new_path);
    diff_and_notify_path(
        tree,
        &old_path,
        &state.active_path,
        WidgetEvent::ActiveChanged,
        ctx,
    )
}

fn prune_captures_and_active(
    tree: &mut Tree,
    root: NodeId,
    state: &mut InputState,
    ctx: &mut Context,
) -> UpdateResult {
    let mut update = UpdateResult::empty();

    if let Some(cap_id) = state.exclusive_capture
        && !is_live_active_in_subtree(tree, root, cap_id)
    {
        state.exclusive_capture = None;
        update |= notify_if_present(tree, cap_id, WidgetEvent::CaptureLost, ctx);
    }

    let mut dropped_shared = Vec::new();
    state.shared_captures.retain(|&cap_id| {
        if is_live_active_in_subtree(tree, root, cap_id) {
            true
        } else {
            dropped_shared.push(cap_id);
            false
        }
    });
    for cap_id in dropped_shared {
        update |= notify_if_present(tree, cap_id, WidgetEvent::CaptureLost, ctx);
    }

    if !state.active_path.is_empty()
        && !state
            .active_path
            .iter()
            .all(|&id| is_live_active_in_subtree(tree, root, id))
    {
        update |= sync_active_path(tree, state, Vec::new(), ctx);
    }

    update
}

fn prune_hover_path(
    tree: &mut Tree,
    root: NodeId,
    state: &mut InputState,
    ctx: &mut Context,
) -> UpdateResult {
    if state.hover_path.is_empty() {
        return UpdateResult::empty();
    }
    let valid_len = state
        .hover_path
        .iter()
        .take_while(|&&id| is_live_active_in_subtree(tree, root, id))
        .count();
    if valid_len == state.hover_path.len() {
        return UpdateResult::empty();
    }
    let new_path = state.hover_path[..valid_len].to_vec();
    sync_hover_path(tree, state, new_path, ctx)
}

// ----------------------------------------------------------------------------
// Stage 2: Single-node direct delivery
// ----------------------------------------------------------------------------

fn local_event_for_path(
    tree: &Tree,
    ids: &[NodeId],
    event: &DeviceEvent,
) -> Option<(Bounds, DeviceEvent)> {
    let mut local_event = event.clone();
    let mut last_bounds = None;
    for &id in ids {
        let placement = tree.node_ref(id)?.placement()?;
        local_event = local_event.transform(placement.affine());
        last_bounds = Some(placement.bounds());
    }
    Some((last_bounds?, local_event))
}

fn deliver_direct(
    tree: &mut Tree,
    root: NodeId,
    id: NodeId,
    event: &DeviceEvent,
    ctx: &mut Context,
) -> Option<InputResult> {
    let ids = ancestor_path(tree, root, id)?;
    let (bounds, local_event) = local_event_for_path(tree, &ids, event)?;
    let mut node_ctx = ctx.for_focus_node(id);
    let response = tree
        .node_ref_mut(id)?
        .body_mut()
        .input(bounds, &local_event, &mut node_ctx);
    if !response.update.is_empty() {
        tree.invalidate_node(id, response.update);
    }
    Some(response)
}

// ----------------------------------------------------------------------------
// Stage 3: Normal path dispatch (preview_input root->target, input target->root)
// ----------------------------------------------------------------------------

#[derive(Default)]
struct NormalDispatch {
    result: InputResult,
    delivered_input: Vec<NodeId>,
    input_captures: Vec<(NodeId, PointerCapture)>,
    preview_captures: Vec<(NodeId, PointerCapture)>,
}

fn dispatch_normal_path(
    tree: &mut Tree,
    ids: &[NodeId],
    event: &DeviceEvent,
    ctx: &mut Context,
) -> NormalDispatch {
    let mut local_event = event.clone();
    let mut path = Vec::with_capacity(ids.len());
    for &id in ids {
        let Some(placement) = tree.node_ref(id).and_then(|node| node.placement()) else {
            return NormalDispatch::default();
        };
        local_event = local_event.transform(placement.affine());
        path.push((id, placement.bounds(), local_event.clone()));
    }

    let mut result = InputResult::default();
    let mut deepest_changed: Option<usize> = None;
    let mut delivered_input = Vec::new();
    let mut input_captures = Vec::new();
    let mut preview_captures = Vec::new();

    let preview = (0..path.len()).map(|index| (index, true));
    let bubble = (0..path.len()).rev().map(|index| (index, false));
    for (index, is_preview) in preview.chain(bubble) {
        let (id, bounds, event) = &path[index];
        let widget = tree
            .node_ref_mut(*id)
            .expect("input callbacks cannot remove nodes")
            .body_mut();
        let mut node_ctx = ctx.for_focus_node(*id);
        let response = if is_preview {
            widget.preview_input(*bounds, event, &mut node_ctx)
        } else {
            widget.input(*bounds, event, &mut node_ctx)
        };
        result.update |= response.update;
        if response.update.contains(UpdateResult::RENDER) {
            tree.invalidate_node(*id, UpdateResult::RENDER);
        }
        if response.update.contains(UpdateResult::LAYOUT) {
            deepest_changed = Some(deepest_changed.map_or(index, |old| old.max(index)));
        }
        if is_preview {
            if response.capture != PointerCapture::None {
                preview_captures.push((*id, response.capture));
            }
        } else {
            delivered_input.push(*id);
            input_captures.push((*id, response.capture));
        }
        if response.propagation == InputPropagation::Stop {
            result.propagation = InputPropagation::Stop;
            break;
        }
    }

    // All layout requests lie on the hit path, so the deepest one covers them all,
    // including ancestors whose input callback was skipped by Stop.
    if let Some(last) = deepest_changed {
        tree.invalidate_node(path[last].0, UpdateResult::LAYOUT);
    }

    NormalDispatch {
        result,
        delivered_input,
        input_captures,
        preview_captures,
    }
}

// ----------------------------------------------------------------------------
// Stage 4: Undelivered Shared capture delivery & lease updates
// ----------------------------------------------------------------------------

fn z_order_path(tree: &Tree, root: NodeId, id: NodeId) -> SmallVec<[usize; 8]> {
    let mut path = SmallVec::new();
    let mut current = id;
    while current != root {
        let Some(parent_id) = tree.node_ref(current).and_then(|n| n.parent()) else {
            break;
        };
        let Some(parent) = tree.node_ref(parent_id) else {
            break;
        };
        if let Some(rank) =
            (0..parent.child_count()).find(|&idx| parent.child_id_at_z_order_index(idx) == current)
        {
            path.push(rank);
        }
        current = parent_id;
    }
    path.reverse();
    path
}

fn cmp_reverse_paint_order(a: &[usize], b: &[usize]) -> Ordering {
    for (za, zb) in a.iter().zip(b.iter()) {
        match zb.cmp(za) {
            Ordering::Equal => continue,
            non_eq => return non_eq,
        }
    }
    // Descendant is painted in front of its ancestor.
    b.len().cmp(&a.len())
}

fn sort_reverse_paint_order(tree: &Tree, root: NodeId, nodes: &mut [NodeId]) {
    if nodes.len() <= 1 {
        return;
    }
    nodes.sort_by(|&a, &b| {
        cmp_reverse_paint_order(&z_order_path(tree, root, a), &z_order_path(tree, root, b))
    });
}

/// Deliver directly to snapshotted `Shared` capture holders that did not already receive
/// `input()` during normal path dispatch (Option 1 deduplication).
///
/// Kept isolated as a single function so changing to a separate unconditional capture phase
/// or callback later is a localized edit.
fn dispatch_undelivered_shared_captures(
    tree: &mut Tree,
    root: NodeId,
    shared_snapshot: &[NodeId],
    delivered_input: &[NodeId],
    event: &DeviceEvent,
    ctx: &mut Context,
) -> (UpdateResult, Vec<(NodeId, PointerCapture)>) {
    let mut update = UpdateResult::empty();
    let mut responses = Vec::new();
    for &cap_id in shared_snapshot {
        if delivered_input.contains(&cap_id) {
            continue;
        }
        if !is_live_active_in_subtree(tree, root, cap_id) {
            continue;
        }
        if let Some(response) = deliver_direct(tree, root, cap_id, event, ctx) {
            update |= response.update;
            responses.push((cap_id, response.capture));
        }
    }
    (update, responses)
}

fn apply_capture_updates(
    tree: &mut Tree,
    state: &mut InputState,
    shared_before: &[NodeId],
    responses: &[(NodeId, PointerCapture)],
    ctx: &mut Context,
) -> UpdateResult {
    let mut update = UpdateResult::empty();

    if let Some(&(winner, _)) = responses
        .iter()
        .find(|&&(_, capture)| capture == PointerCapture::Exclusive)
    {
        for &old_cap in shared_before {
            let voluntarily_released = responses
                .iter()
                .any(|&(id, capture)| id == old_cap && capture == PointerCapture::None);
            if old_cap != winner && !voluntarily_released {
                update |= notify_if_present(tree, old_cap, WidgetEvent::CaptureLost, ctx);
            }
        }
        state.shared_captures.clear();
        state.exclusive_capture = Some(winner);
        return update;
    }

    for &(id, capture) in responses {
        match capture {
            PointerCapture::Shared => state.add_shared_capture(id),
            PointerCapture::None => state.remove_shared_capture(id),
            PointerCapture::Exclusive => unreachable!("handled above"),
        }
    }
    update
}

// ----------------------------------------------------------------------------
// Stage 5: Declarative cursor resolution
// ----------------------------------------------------------------------------

/// Map a root-local point down a root-to-node chain, yielding each node's local coordinates.
fn local_points_along_path(
    tree: &Tree,
    nodes: &[NodeId],
    root_point: Point,
) -> Vec<(NodeId, Bounds, Point)> {
    let mut point = root_point;
    let mut mapped = Vec::with_capacity(nodes.len());
    for &id in nodes {
        let Some(node) = tree.node_ref(id) else {
            break;
        };
        let Some(placement) = node.placement() else {
            break;
        };
        let Some(local) = placement.local_point(point) else {
            break;
        };
        point = local;
        mapped.push((id, placement.bounds(), local));
    }
    mapped
}

fn query_cursor_along_path(
    tree: &Tree,
    nodes: &[NodeId],
    root_point: Point,
    ctx: &mut Context,
) -> Option<CursorIcon> {
    let mut scoped = ctx.unobserved();
    let mapped = local_points_along_path(tree, nodes, root_point);
    mapped.iter().rev().find_map(|&(id, bounds, point)| {
        let node = tree.node_ref(id)?;
        node.body().cursor(bounds, point, &mut scoped)
    })
}

fn query_cursor_for_node(
    tree: &Tree,
    root: NodeId,
    id: NodeId,
    root_point: Point,
    ctx: &mut Context,
) -> Option<CursorIcon> {
    let path = ancestor_path(tree, root, id)?;
    let mapped = local_points_along_path(tree, &path, root_point);
    let &(last_id, bounds, point) = mapped.last()?;
    if last_id != id {
        return None;
    }
    let mut scoped = ctx.unobserved();
    tree.node_ref(id)?.body().cursor(bounds, point, &mut scoped)
}

fn resolve_cursor(
    tree: &Tree,
    root: NodeId,
    state: &InputState,
    env: FrameEnv,
    platform: &mut PlatformState,
    services: &mut SharedServices,
) -> CursorIcon {
    let icon = {
        let mut ctx = Context::new(env, Some(platform), services);
        if let Some(cap_id) = state.exclusive_capture {
            state
                .last_known_pos
                .and_then(|pos| {
                    let path = ancestor_path(tree, root, cap_id)?;
                    query_cursor_along_path(tree, &path, pos, &mut ctx)
                })
                .unwrap_or(CursorIcon::Default)
        } else {
            let hover_icon = state.last_pointer_pos.and_then(|pos| {
                query_cursor_along_path(tree, &state.hover_path, pos, &mut ctx)
            });
            hover_icon
                .or_else(|| {
                    let pos = state.last_known_pos?;
                    let mut shared = state.shared_captures.clone();
                    sort_reverse_paint_order(tree, root, &mut shared);
                    shared
                        .into_iter()
                        .find_map(|cap_id| query_cursor_for_node(tree, root, cap_id, pos, &mut ctx))
                })
                .unwrap_or(CursorIcon::Default)
        }
    };
    platform.set_cursor_icon(icon);
    icon
}

// ----------------------------------------------------------------------------
// Stage 6: Declarative IME resolution
// ----------------------------------------------------------------------------

fn compose_path_affine(tree: &Tree, path: &[NodeId]) -> Option<(Bounds, Matrix4<f32>)> {
    let mut world = Matrix4::identity();
    let mut last_bounds = None;
    for &id in path {
        let placement = tree.node_ref(id)?.placement()?;
        world *= placement.affine();
        last_bounds = Some(placement.bounds());
    }
    Some((last_bounds?, world))
}

fn transform_rect_aabb(
    world: &Matrix4<f32>,
    position: [f32; 2],
    size: [f32; 2],
) -> Option<([f32; 2], [f32; 2])> {
    let x0 = position[0];
    let y0 = position[1];
    let x1 = x0 + size[0];
    let y1 = y0 + size[1];
    let corners = [
        world * Vector4::new(x0, y0, 0.0, 1.0),
        world * Vector4::new(x1, y0, 0.0, 1.0),
        world * Vector4::new(x0, y1, 0.0, 1.0),
        world * Vector4::new(x1, y1, 0.0, 1.0),
    ];
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for corner in corners {
        if !corner.x.is_finite() || !corner.y.is_finite() {
            return None;
        }
        min_x = min_x.min(corner.x);
        min_y = min_y.min(corner.y);
        max_x = max_x.max(corner.x);
        max_y = max_y.max(corner.y);
    }
    Some(([min_x, min_y], [max_x - min_x, max_y - min_y]))
}

/// Synchronize OS IME enablement and logical cursor area from the currently focused widget's
/// declarative [`Widget::ime`](crate::widget::Widget::ime) into `platform`.
fn resolve_ime(
    tree: &Tree,
    root: NodeId,
    state: &InputState,
    env: FrameEnv,
    platform: &mut PlatformState,
    services: &mut SharedServices,
) {
    let resolved = if state.window_focused
        && let Some(focus_id) = state.focus_target
        && is_valid_focus_target(tree, root, focus_id)
        && let Some(path) = ancestor_path(tree, root, focus_id)
        && let Some((bounds, world)) = compose_path_affine(tree, &path)
    {
        let mut ctx = Context::new(env, Some(platform), services);
        let mut scoped = ctx.unobserved();
        tree.node_ref(focus_id)
            .and_then(|node| node.body().ime(bounds, &mut scoped))
            .map(|config| {
                let area = config
                    .cursor_area
                    .and_then(|rect| transform_rect_aabb(&world, rect.position, rect.size));
                area
            })
    } else {
        None
    };

    match resolved {
        Some(Some((pos, size))) => {
            platform.set_ime_allowed(true);
            platform.set_ime_cursor_area(pos, size);
        }
        Some(None) => {
            platform.set_ime_allowed(true);
            platform.clear_ime_cursor_area();
        }
        None => {
            platform.set_ime_allowed(false);
            platform.clear_ime_cursor_area();
        }
    }
}

// ----------------------------------------------------------------------------
// Hit-testing
// ----------------------------------------------------------------------------

/// Reverse paint order: frontmost child's subtree first, then this widget itself,
/// governed by each widget's [`HitPolicy`](crate::widget::HitPolicy).
/// Assumes parent content is behind children.
fn hit_test(tree: &Tree, id: NodeId, point: Point, ctx: &mut Context) -> Option<NodeId> {
    let node = tree.node_ref(id)?;
    // Retiring widgets still paint, but the entire subtree stops receiving new input.
    if !node.is_active() || node.is_window() {
        return None;
    }
    let mut scoped = ctx.unobserved();
    let placement = node.placement()?;
    let point = placement.local_point(point)?;
    let policy = node.body().hit_policy();

    let inside = if policy.clips_children() {
        let inside = node.body().is_inside(placement.bounds(), point, &mut scoped);
        if !inside {
            return None;
        }
        Some(true)
    } else {
        None
    };

    for index in (0..node.child_count()).rev() {
        let child = node.child_id_at_z_order_index(index);
        if let Some(target) = hit_test(tree, child, point, &mut scoped) {
            return Some(target);
        }
    }

    if !policy.hits_self() {
        return None;
    }

    let is_inside =
        inside.unwrap_or_else(|| node.body().is_inside(placement.bounds(), point, &mut scoped));
    is_inside.then_some(id)
}

#[cfg(test)]
pub(crate) fn hit_test_for_test(
    tree: &Tree,
    id: NodeId,
    point: Point,
    ctx: &mut Context,
) -> Option<NodeId> {
    hit_test(tree, id, point, ctx)
}
