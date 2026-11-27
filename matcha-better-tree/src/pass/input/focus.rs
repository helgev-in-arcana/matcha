//! Keyboard focus state machine, Tab traversal, keyboard/IME dispatch, and declarative IME resolution.

use matcha_window::event::device_event::{
    DeviceEvent, ElementState, ImeEvent, Key, KeyInput, NamedKey,
};
use nalgebra::{Matrix4, Vector4};

use super::routing::{
    active_ancestor_path, deliver_direct, diff_and_notify_path, dispatch_normal_path,
};
use crate::arena::Id as NodeId;
use crate::context::{Context, PendingFocusRequest};
use crate::env::FrameEnv;
use crate::metrics::Bounds;
use crate::services::platform::{PlatformState, SharedServices};
use crate::tree::Tree;
use crate::widget::input::{FocusReason, InputPropagation, InputResult, WidgetEvent};
use crate::widget::lifecycle::UpdateResult;

struct LogicalFocus {
    /// Invariant: non-empty `root -> target` chain; `target()` is always `*path.last().unwrap()`.
    path: Vec<NodeId>,
    reason: FocusReason,
    /// Invariant: always `false` while `!window_focused` (cleared on focus loss or target change).
    is_composing: bool,
}

impl LogicalFocus {
    fn new(path: Vec<NodeId>, reason: FocusReason) -> Self {
        debug_assert!(!path.is_empty());
        Self {
            path,
            reason,
            is_composing: false,
        }
    }

    fn target(&self) -> NodeId {
        *self.path.last().expect("LogicalFocus path is non-empty")
    }
}

pub(super) struct FocusState {
    window_focused: bool,
    logical: Option<LogicalFocus>,
}

impl Default for FocusState {
    fn default() -> Self {
        Self {
            window_focused: true,
            logical: None,
        }
    }
}

impl FocusState {
    fn active_path(&self) -> &[NodeId] {
        if self.window_focused {
            self.logical.as_ref().map_or(&[], |f| f.path.as_slice())
        } else {
            &[]
        }
    }

    fn set_target(
        &mut self,
        tree: &mut Tree,
        new_path: Option<Vec<NodeId>>,
        reason: FocusReason,
        ctx: &mut Context,
    ) -> UpdateResult {
        let new_target = new_path.as_ref().and_then(|p| p.last().copied());
        let prev_composing = self.window_focused
            && self
                .logical
                .as_ref()
                .is_some_and(|f| Some(f.target()) == new_target && f.is_composing);

        let next = new_path.map(|path| {
            let mut logical = LogicalFocus::new(path, reason);
            logical.is_composing = prev_composing;
            logical
        });
        let previous = std::mem::replace(&mut self.logical, next);

        if !self.window_focused {
            return UpdateResult::empty();
        }
        let old_path = previous.as_ref().map_or(&[][..], |f| f.path.as_slice());
        let new_path = self.logical.as_ref().map_or(&[][..], |f| f.path.as_slice());
        diff_and_notify_path(
            tree,
            old_path,
            new_path,
            |presence| WidgetEvent::FocusChanged {
                presence: presence.into_focus(),
                reason,
            },
            ctx,
        )
    }

    pub fn validate(&mut self, tree: &mut Tree, root: NodeId, ctx: &mut Context) -> UpdateResult {
        let Some(logical) = &self.logical else {
            return UpdateResult::empty();
        };
        if path_still_matches(tree, root, &logical.path) {
            return UpdateResult::empty();
        }
        let previous_target = logical.target();
        let previous_reason = logical.reason;
        let resolved = resolve_surviving_focus(tree, root, &logical.path);
        let resolved_target = resolved.as_ref().and_then(|p| p.last().copied());
        let reason = if resolved_target == Some(previous_target) {
            previous_reason
        } else {
            FocusReason::Programmatic
        };
        self.set_target(tree, resolved, reason, ctx)
    }

    pub fn drain_pending(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        ctx: &mut Context,
    ) -> UpdateResult {
        const MAX_FOCUS_STEPS: usize = 8;
        let mut update = UpdateResult::empty();
        for _ in 0..MAX_FOCUS_STEPS {
            let Some(request) = ctx.take_pending_focus() else {
                break;
            };
            update |= self.apply_request(tree, root, request, ctx);
        }
        update
    }

    fn apply_request(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        request: PendingFocusRequest,
        ctx: &mut Context,
    ) -> UpdateResult {
        match request {
            PendingFocusRequest::Request(node_id) => {
                if let Some(path) = valid_focus_path(tree, root, node_id) {
                    self.set_target(tree, Some(path), FocusReason::Programmatic, ctx)
                } else {
                    UpdateResult::empty()
                }
            }
            PendingFocusRequest::Release(node_id) => {
                if self.logical.as_ref().map(LogicalFocus::target) == Some(node_id) {
                    self.set_target(tree, None, FocusReason::Programmatic, ctx)
                } else {
                    UpdateResult::empty()
                }
            }
        }
    }

    /// Auto-focus the deepest focusable node along `hit_path` (or clear focus on miss).
    pub fn focus_from_pointer_press(
        &mut self,
        tree: &mut Tree,
        hit_path: &[NodeId],
        ctx: &mut Context,
    ) -> UpdateResult {
        let focus_path = deepest_focusable_in_path(tree, hit_path);
        self.set_target(tree, focus_path, FocusReason::Pointer, ctx)
    }

    pub fn handle_keyboard(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        event: &DeviceEvent,
        key_input: Option<&KeyInput>,
        ctx: &mut Context,
    ) -> InputResult {
        let mut result = InputResult::default();
        result.update |= self.validate(tree, root, ctx);
        result.update |= self.drain_pending(tree, root, ctx);

        if !self.window_focused {
            return result;
        }

        let is_composing = self.logical.as_ref().is_some_and(|f| f.is_composing);
        if key_input.is_some_and(|key| should_suppress_key_during_composition(is_composing, key)) {
            return result;
        }

        let root_only = [root];
        let active = self.active_path();
        let target_path = if active.is_empty() {
            &root_only[..]
        } else {
            active
        };
        let dispatched = dispatch_normal_path(tree, target_path, event, ctx);
        result.update |= dispatched.result.update;
        result.propagation = dispatched.result.propagation;
        result.update |= self.drain_pending(tree, root, ctx);

        let is_composing = self.logical.as_ref().is_some_and(|f| f.is_composing);
        if dispatched.result.propagation == InputPropagation::Continue
            && !is_composing
            && let Some(backward) = key_input.and_then(tab_direction)
        {
            let stops = collect_tab_stops(tree, root);
            let current = self.logical.as_ref().map(LogicalFocus::target);
            if let Some(next_id) = next_tab_stop(&stops, current, backward)
                && let Some(path) = active_ancestor_path(tree, root, next_id)
            {
                result.update |= self.set_target(tree, Some(path), FocusReason::Keyboard, ctx);
                result.update |= self.drain_pending(tree, root, ctx);
            }
        }
        result
    }

    pub fn handle_ime(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        event: &DeviceEvent,
        ime_event: &ImeEvent,
        ctx: &mut Context,
    ) -> InputResult {
        let mut result = InputResult::default();
        result.update |= self.validate(tree, root, ctx);
        result.update |= self.drain_pending(tree, root, ctx);

        if self.window_focused
            && let Some(logical) = &mut self.logical
        {
            match ime_event {
                ImeEvent::Preedit { text, .. } => logical.is_composing = !text.is_empty(),
                ImeEvent::Commit { .. } | ImeEvent::Disabled => logical.is_composing = false,
                ImeEvent::Enabled => {}
            }
            let focus_id = logical.target();
            if let Some(response) = deliver_direct(tree, root, focus_id, event, ctx) {
                result.update |= response.update;
                result.propagation = response.propagation;
            }
            result.update |= self.drain_pending(tree, root, ctx);
        }
        result
    }

    /// Retain logical focus path and reason for `on_window_focus_gained`, while clearing
    /// composition and notifying `FocusChanged(None)` along the active focus path.
    pub fn on_window_focus_lost(&mut self, tree: &mut Tree, ctx: &mut Context) -> UpdateResult {
        if !self.window_focused {
            return UpdateResult::empty();
        }
        self.window_focused = false;
        let Some(logical) = &mut self.logical else {
            return UpdateResult::empty();
        };
        logical.is_composing = false;
        diff_and_notify_path(
            tree,
            &logical.path,
            &[],
            |presence| WidgetEvent::FocusChanged {
                presence: presence.into_focus(),
                reason: FocusReason::Programmatic,
            },
            ctx,
        )
    }

    /// Restore retained logical focus (with ancestor fallback if the target disappeared).
    pub fn on_window_focus_gained(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        ctx: &mut Context,
    ) -> UpdateResult {
        let was_focused = self.window_focused;
        self.window_focused = true;
        let mut update = if was_focused {
            self.validate(tree, root, ctx)
        } else if let Some(prev) = self.logical.take() {
            let preserved_reason = prev.reason;
            if let Some(path) = resolve_surviving_focus(tree, root, &prev.path) {
                let notify = diff_and_notify_path(
                    tree,
                    &[],
                    &path,
                    |presence| WidgetEvent::FocusChanged {
                        presence: presence.into_focus(),
                        reason: preserved_reason,
                    },
                    ctx,
                );
                self.logical = Some(LogicalFocus::new(path, preserved_reason));
                notify
            } else {
                UpdateResult::empty()
            }
        } else {
            UpdateResult::empty()
        };
        update |= self.drain_pending(tree, root, ctx);
        update
    }

    /// Synchronize OS IME enablement and logical cursor area from the currently focused widget's
    /// declarative [`Widget::ime`](crate::widget::Widget::ime) into `platform`.
    pub fn resolve_ime(
        &self,
        tree: &Tree,
        root: NodeId,
        env: FrameEnv,
        platform: &mut PlatformState,
        services: &mut SharedServices,
    ) {
        let resolved = if self.window_focused
            && let Some(logical) = &self.logical
        {
            let focus_id = logical.target();
            let owned_path;
            let path = if path_still_matches(tree, root, &logical.path) {
                Some(logical.path.as_slice())
            } else {
                owned_path = valid_focus_path(tree, root, focus_id);
                owned_path.as_deref()
            };
            if let Some(path) = path
                && let Some((bounds, world)) = compose_path_affine(tree, path)
            {
                let mut ctx = Context::new(env, Some(&*platform), services);
                tree.node_ref(focus_id)
                    .and_then(|node| node.body().ime(bounds, &mut ctx))
                    .map(|config| {
                        config
                            .cursor_area
                            .and_then(|rect| transform_rect_aabb(&world, rect.position, rect.size))
                    })
            } else {
                None
            }
        } else {
            None
        };

        match resolved {
            Some(area) => platform.set_ime_state(true, area),
            None => platform.set_ime_state(false, None),
        }
    }
}

fn valid_focus_path(tree: &Tree, root: NodeId, id: NodeId) -> Option<Vec<NodeId>> {
    if !tree
        .node_ref(id)
        .is_some_and(|node| node.body().focus_policy().is_focusable())
    {
        return None;
    }
    active_ancestor_path(tree, root, id)
}

/// Zero-allocation fast-path verifying that a cached `root -> target` focus chain is still
/// intact, active, non-window, and ends at a focusable widget.
fn path_still_matches(tree: &Tree, root: NodeId, path: &[NodeId]) -> bool {
    let Some((&first, rest)) = path.split_first() else {
        return false;
    };
    if first != root {
        return false;
    }
    let Some(root_node) = tree.node_ref(first) else {
        return false;
    };
    if !root_node.is_active() || root_node.is_window() {
        return false;
    }
    let mut prev_id = first;
    let mut last_node = root_node;
    for &id in rest {
        let Some(node) = tree.node_ref(id) else {
            return false;
        };
        if !node.is_active() || node.is_window() || node.parent() != Some(prev_id) {
            return false;
        }
        prev_id = id;
        last_node = node;
    }
    last_node.body().focus_policy().is_focusable()
}

/// Validate the previous focus target and, if it is gone or no longer focusable, fall back
/// to the deepest surviving `Active` focusable ancestor from the previously stored focus path.
///
/// Isolated as a single function so focus-loss fallback policy can be swapped later
/// without touching other layers.
fn resolve_surviving_focus(
    tree: &Tree,
    root: NodeId,
    previous_path: &[NodeId],
) -> Option<Vec<NodeId>> {
    previous_path
        .iter()
        .rev()
        .find_map(|&id| valid_focus_path(tree, root, id))
}

fn deepest_focusable_in_path(tree: &Tree, hit_path: &[NodeId]) -> Option<Vec<NodeId>> {
    for (idx, &id) in hit_path.iter().enumerate().rev() {
        if tree
            .node_ref(id)
            .is_some_and(|node| node.body().focus_policy().is_focusable())
        {
            return Some(hit_path[..=idx].to_vec());
        }
    }
    None
}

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
