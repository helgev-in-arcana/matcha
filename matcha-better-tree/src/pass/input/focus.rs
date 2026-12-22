//! Keyboard focus state machine, Tab traversal, keyboard/IME dispatch, and declarative IME resolution.

use matcha_window::event::device_event::{
    DeviceEvent, ElementState, ImeEvent, Key, KeyInput, NamedKey,
};
use nalgebra::{Matrix4, Vector4};
use smallvec::SmallVec;

use super::routing::{
    active_ancestors, active_visual_path, collect_active_portals, deliver_direct,
    diff_and_notify_path, dispatch_normal_path, is_live_active_in_subtree,
};
use crate::arena::Id as NodeId;
use crate::context::{Context, PendingFocusRequest};
use crate::env::FrameEnv;
use crate::metrics::Bounds;
use crate::provide::InheritedScope;
use crate::services::{PlatformState, SharedServices};
use crate::tree::Tree;
use crate::tree::node::UiNode;
use crate::widget::input::{
    FocusHandle, FocusPolicy, FocusReason, ImeConfig, InputEffect, Propagation, WidgetEvent,
};
use crate::widget::lifecycle::Dirty;

struct LogicalFocus {
    /// Invariant: non-empty `root -> target` chain; `target()` is always `*path.last().unwrap()`.
    path: Vec<NodeId>,
    reason: FocusReason,
    /// Invariant: always `false` while `!window_focused` (cleared on focus loss or target change).
    is_composing: bool,
}

impl LogicalFocus {
    fn target(&self) -> NodeId {
        *self.path.last().expect("LogicalFocus path is non-empty")
    }
}

struct RestoreEntry {
    scope: NodeId,
    /// Visual focus path held immediately before entering `scope` (empty if unfocused).
    return_path: Vec<NodeId>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TargetTransition {
    /// Voluntary focus move (pointer, Tab, programmatic request/transfer/release).
    /// Clearing focus drops `restore_stack`.
    Voluntary,
    /// Framework-driven focus maintenance (`validate` or `on_window_focus_gained`).
    /// Clearing focus preserves still-active `restore_stack` entries.
    Validation,
}

pub(super) struct FocusState {
    window_focused: bool,
    logical: Option<LogicalFocus>,
    restore_stack: Vec<RestoreEntry>,
}

impl Default for FocusState {
    fn default() -> Self {
        Self {
            window_focused: true,
            logical: None,
            restore_stack: Vec::new(),
        }
    }
}

impl FocusState {
    pub fn logical_target(&self) -> Option<NodeId> {
        self.logical.as_ref().map(LogicalFocus::target)
    }

    pub fn sync(&mut self, tree: &mut Tree, root: NodeId, ctx: &mut Context) -> Dirty {
        let update = self.validate(tree, root, ctx);
        update | self.drain_pending(tree, root, ctx)
    }

    fn set_target(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        new_path: Option<Vec<NodeId>>,
        reason: FocusReason,
        transition: TargetTransition,
        ctx: &mut Context,
    ) -> Dirty {
        let new_path = new_path.filter(|path| !path.is_empty());
        let previous = self.logical.take();
        let old_path = previous.as_ref().map_or(&[][..], |f| f.path.as_slice());

        match &new_path {
            Some(path) => {
                if let Some(&new_target) = path.last() {
                    let new_scopes = restore_scopes_of(tree, root, new_target);
                    self.restore_stack
                        .retain(|entry| new_scopes.contains(&entry.scope));
                    for scope in new_scopes {
                        if !self.restore_stack.iter().any(|entry| entry.scope == scope) {
                            self.restore_stack.push(RestoreEntry {
                                scope,
                                return_path: old_path.to_vec(),
                            });
                        }
                    }
                }
            }
            None => match transition {
                TargetTransition::Voluntary => self.restore_stack.clear(),
                TargetTransition::Validation => {
                    self.restore_stack
                        .retain(|entry| is_active_restore_scope(tree, root, entry.scope));
                }
            },
        }

        self.logical = new_path.map(|path| {
            let is_composing = previous
                .as_ref()
                .is_some_and(|old| old.is_composing && path.last() == Some(&old.target()));
            LogicalFocus {
                path,
                reason,
                is_composing,
            }
        });
        ctx.set_focused_node(self.logical_target());

        if !self.window_focused {
            return Dirty::empty();
        }
        let new_path = self.logical.as_ref().map_or(&[][..], |f| f.path.as_slice());
        diff_and_notify_path(
            tree,
            old_path,
            new_path,
            |presence| WidgetEvent::FocusChanged { presence, reason },
            ctx,
        )
    }

    fn validate(&mut self, tree: &mut Tree, root: NodeId, ctx: &mut Context) -> Dirty {
        let Some(logical) = &self.logical else {
            if let Some(restored) = self.pop_restore_target(tree, root) {
                return self.set_target(
                    tree,
                    root,
                    Some(restored),
                    FocusReason::Programmatic,
                    TargetTransition::Validation,
                    ctx,
                );
            }
            return Dirty::empty();
        };
        if path_still_matches(tree, root, &logical.path) {
            self.restore_stack
                .retain(|entry| is_active_restore_scope(tree, root, entry.scope));
            return Dirty::empty();
        }
        let previous_target = logical.target();
        let previous_reason = logical.reason;
        let previous_path = logical.path.clone();
        let resolved = self.resolve_invalid_focus(tree, root, &previous_path);
        let resolved_target = resolved.as_ref().and_then(|p| p.last().copied());
        let reason = if resolved_target == Some(previous_target) {
            previous_reason
        } else {
            FocusReason::Programmatic
        };
        self.set_target(
            tree,
            root,
            resolved,
            reason,
            TargetTransition::Validation,
            ctx,
        )
    }

    fn resolve_invalid_focus(
        &mut self,
        tree: &Tree,
        root: NodeId,
        previous_path: &[NodeId],
    ) -> Option<Vec<NodeId>> {
        // Drop any still-active top scopes that turned `restore_focus` off without closing.
        while let Some(top) = self.restore_stack.last() {
            if is_live_active_in_subtree(tree, root, top.scope)
                && !is_restore_scope_enabled(tree, top.scope)
            {
                self.restore_stack.pop();
            } else {
                break;
            }
        }
        if let Some(top) = self.restore_stack.last() {
            if is_live_active_in_subtree(tree, root, top.scope) {
                // Top restore scope is still active: keep focus inside it if a focusable
                // ancestor survives, otherwise drop to None while keeping the scope stacked.
                resolve_surviving_focus_within(tree, root, top.scope, previous_path)
            } else {
                // Top restore scope exited or unmounted: unwind dead scopes to restore prior focus.
                self.pop_restore_target(tree, root)
            }
        } else {
            resolve_surviving_focus(tree, root, previous_path)
        }
    }

    fn pop_restore_target(&mut self, tree: &Tree, root: NodeId) -> Option<Vec<NodeId>> {
        let mut outermost_dead = None;
        while let Some(top) = self.restore_stack.last() {
            if is_live_active_in_subtree(tree, root, top.scope) {
                if is_restore_scope_enabled(tree, top.scope) {
                    break;
                }
                self.restore_stack.pop();
                continue;
            }
            outermost_dead = self.restore_stack.pop();
        }
        let entry = outermost_dead?;
        if entry.return_path.is_empty() {
            return None;
        }
        if let Some(enclosing) = self.restore_stack.last() {
            resolve_surviving_focus_within(tree, root, enclosing.scope, &entry.return_path)
        } else {
            resolve_surviving_focus(tree, root, &entry.return_path)
        }
    }

    /// Whether `caller` currently holds direct or descendant focus in this window,
    /// crossing detached layer portals via logical `active_ancestors`.
    fn holds_focus(&self, tree: &Tree, root: NodeId, caller: NodeId) -> bool {
        let Some(target) = self.logical_target() else {
            return false;
        };
        for ancestor in active_ancestors(tree, target) {
            if ancestor == caller {
                return true;
            }
            if ancestor == root {
                break;
            }
        }
        false
    }

    pub fn drain_pending(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        ctx: &mut Context,
    ) -> Dirty {
        const MAX_FOCUS_STEPS: usize = 8;
        let mut update = Dirty::empty();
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
    ) -> Dirty {
        match request {
            PendingFocusRequest::Request(node_id) => {
                if let Some(path) = resolve_focus_target_or_delegate(tree, root, node_id) {
                    self.set_target(
                        tree,
                        root,
                        Some(path),
                        FocusReason::Programmatic,
                        TargetTransition::Voluntary,
                        ctx,
                    )
                } else {
                    Dirty::empty()
                }
            }
            PendingFocusRequest::RequestWithin(container) => {
                if let Some(path) = resolve_focus_within(tree, root, container) {
                    self.set_target(
                        tree,
                        root,
                        Some(path),
                        FocusReason::Programmatic,
                        TargetTransition::Voluntary,
                        ctx,
                    )
                } else {
                    Dirty::empty()
                }
            }
            PendingFocusRequest::RequestHandle(handle) => {
                if let Some(path) = resolve_focus_for_handle(tree, root, handle) {
                    self.set_target(
                        tree,
                        root,
                        Some(path),
                        FocusReason::Programmatic,
                        TargetTransition::Voluntary,
                        ctx,
                    )
                } else {
                    Dirty::empty()
                }
            }
            PendingFocusRequest::Release { caller } => {
                if self.holds_focus(tree, root, caller) {
                    self.set_target(
                        tree,
                        root,
                        None,
                        FocusReason::Programmatic,
                        TargetTransition::Voluntary,
                        ctx,
                    )
                } else {
                    Dirty::empty()
                }
            }
            PendingFocusRequest::Transfer { caller, target } => {
                if self.holds_focus(tree, root, caller)
                    && let Some(path) = resolve_focus_target_or_delegate(tree, root, target)
                {
                    self.set_target(
                        tree,
                        root,
                        Some(path),
                        FocusReason::Programmatic,
                        TargetTransition::Voluntary,
                        ctx,
                    )
                } else {
                    Dirty::empty()
                }
            }
            PendingFocusRequest::TransferHandle { caller, handle } => {
                if self.holds_focus(tree, root, caller)
                    && let Some(path) = resolve_focus_for_handle(tree, root, handle)
                {
                    self.set_target(
                        tree,
                        root,
                        Some(path),
                        FocusReason::Programmatic,
                        TargetTransition::Voluntary,
                        ctx,
                    )
                } else {
                    Dirty::empty()
                }
            }
        }
    }

    /// Auto-focus the deepest focusable (or delegating) node along `hit_path` (or clear on miss).
    pub fn focus_from_pointer_press(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        hit_path: &[NodeId],
        ctx: &mut Context,
    ) -> Dirty {
        let focus_path = resolve_focus_from_hit_path(tree, root, hit_path);
        self.set_target(
            tree,
            root,
            focus_path,
            FocusReason::Pointer,
            TargetTransition::Voluntary,
            ctx,
        )
    }

    pub fn handle_keyboard(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        event: &DeviceEvent,
        key_input: Option<&KeyInput>,
        ctx: &mut Context,
    ) -> InputEffect {
        let mut result = InputEffect {
            dirty: self.sync(tree, root, ctx),
            ..InputEffect::default()
        };

        if !self.window_focused {
            return result;
        }

        let is_composing = self.logical.as_ref().is_some_and(|f| f.is_composing);
        if key_input.is_some_and(|key| should_suppress_key_during_composition(is_composing, key)) {
            return result;
        }

        let root_only = [root];
        let target_path = self
            .logical
            .as_ref()
            .map_or(&root_only[..], |f| f.path.as_slice());
        let dispatched = dispatch_normal_path(tree, target_path, event, ctx, |_, _, _| {});
        result.dirty |= dispatched.dirty;
        result.propagation = dispatched.propagation;
        result.dirty |= self.drain_pending(tree, root, ctx);

        let is_composing = self.logical.as_ref().is_some_and(|f| f.is_composing);
        if dispatched.propagation == Propagation::Continue
            && !is_composing
            && let Some(backward) = key_input.and_then(tab_direction)
        {
            let current = self.logical_target();
            let scope_root = resolve_tab_scope(tree, root, current);
            let stops = collect_tab_stops(tree, scope_root);
            if let Some(next_id) = next_tab_stop(&stops, current, backward)
                && let Some(path) = active_visual_path(tree, root, next_id)
            {
                result.dirty |= self.set_target(
                    tree,
                    root,
                    Some(path),
                    FocusReason::Keyboard,
                    TargetTransition::Voluntary,
                    ctx,
                );
                result.dirty |= self.drain_pending(tree, root, ctx);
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
    ) -> InputEffect {
        let mut result = InputEffect {
            dirty: self.sync(tree, root, ctx),
            ..InputEffect::default()
        };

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
                result.dirty |= response.dirty;
                result.propagation = response.propagation;
            }
            result.dirty |= self.drain_pending(tree, root, ctx);
        }
        result
    }

    /// Retain logical focus path and reason for `on_window_focus_gained`, while clearing
    /// composition and notifying `FocusChanged(None)` along the active focus path.
    pub fn on_window_focus_lost(&mut self, tree: &mut Tree, ctx: &mut Context) -> Dirty {
        if !self.window_focused {
            return Dirty::empty();
        }
        self.window_focused = false;
        let Some(logical) = &mut self.logical else {
            return Dirty::empty();
        };
        logical.is_composing = false;
        diff_and_notify_path(
            tree,
            &logical.path,
            &[],
            |presence| WidgetEvent::FocusChanged {
                presence,
                reason: FocusReason::Programmatic,
            },
            ctx,
        )
    }

    /// Restore retained logical focus (with ancestor fallback / restore-scope unwind if the
    /// target disappeared while unfocused).
    pub fn on_window_focus_gained(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        ctx: &mut Context,
    ) -> Dirty {
        let was_focused = self.window_focused;
        self.window_focused = true;
        let mut update = if was_focused {
            self.validate(tree, root, ctx)
        } else if let Some(prev) = self.logical.take() {
            let path = if path_still_matches(tree, root, &prev.path) {
                Some(prev.path)
            } else {
                self.resolve_invalid_focus(tree, root, &prev.path)
            };
            self.set_target(
                tree,
                root,
                path,
                prev.reason,
                TargetTransition::Validation,
                ctx,
            )
        } else if let Some(restored) = self.pop_restore_target(tree, root) {
            self.set_target(
                tree,
                root,
                Some(restored),
                FocusReason::Programmatic,
                TargetTransition::Validation,
                ctx,
            )
        } else {
            Dirty::empty()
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
        let resolved = self
            .logical
            .as_ref()
            .filter(|_| self.window_focused)
            .and_then(|focus| {
                let mut ctx = Context::new(env, Some(platform), services);
                focus.window_ime(tree, root, &mut ctx)
            });
        platform.set_ime(resolved);
    }
}

impl LogicalFocus {
    fn window_ime(&self, tree: &Tree, root: NodeId, ctx: &mut Context) -> Option<ImeConfig> {
        let target = self.target();
        let rebuilt;
        let path = if path_still_matches(tree, root, &self.path) {
            &self.path
        } else {
            rebuilt = valid_focus_path(tree, root, target)?;
            &rebuilt
        };
        let (bounds, world) = compose_path_affine(tree, path)?;
        let inherited = InheritedScope::resolve_ancestors(tree, target);
        let mut ime_ctx = ctx.unobserved().with_inherited(inherited);
        let config = tree.node_ref(target)?.body().ime(bounds, &mut ime_ctx)?;
        transform_rect_aabb(&world, config)
    }
}

fn valid_focus_path(tree: &Tree, root: NodeId, id: NodeId) -> Option<Vec<NodeId>> {
    if !tree
        .node_ref(id)
        .is_some_and(|node| node.body().focus_policy().is_focusable())
    {
        return None;
    }
    active_visual_path(tree, root, id)
}

/// Zero-allocation fast-path verifying that a cached `visual_root -> target` focus chain is
/// still intact, active, belongs to `root`'s window, and ends at a focusable widget.
fn path_still_matches(tree: &Tree, root: NodeId, path: &[NodeId]) -> bool {
    let Some(&target) = path.last() else {
        return false;
    };
    if !tree
        .node_ref(target)
        .is_some_and(|node| node.body().focus_policy().is_focusable())
    {
        return false;
    }
    let mut ancestors = active_ancestors(tree, target);
    for &expected in path.iter().rev() {
        let Some(actual) = ancestors.next() else {
            return false;
        };
        if actual != expected || tree.node_ref(actual).is_none_or(UiNode::is_detached_layer) {
            return false;
        }
    }
    if path.first() == Some(&root) {
        return true;
    }
    // Portal visual path: path[0] must sit directly under an active detached layer portal
    // whose active logical ancestry reaches `root`.
    let Some(portal_id) = ancestors.next() else {
        return false;
    };
    if tree
        .node_ref(portal_id)
        .is_none_or(|node| !node.is_detached_layer())
    {
        return false;
    }
    portal_id == root || ancestors.any(|id| id == root)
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

fn resolve_surviving_focus_within(
    tree: &Tree,
    root: NodeId,
    scope: NodeId,
    previous_path: &[NodeId],
) -> Option<Vec<NodeId>> {
    previous_path.iter().rev().find_map(|&id| {
        is_live_active_in_subtree(tree, scope, id)
            .then(|| valid_focus_path(tree, root, id))
            .flatten()
    })
}

fn is_restore_scope_enabled(tree: &Tree, id: NodeId) -> bool {
    tree.node_ref(id)
        .is_some_and(|node| node.body().focus_scope().restore_focus)
}

fn is_active_restore_scope(tree: &Tree, root: NodeId, id: NodeId) -> bool {
    is_restore_scope_enabled(tree, id) && is_live_active_in_subtree(tree, root, id)
}

/// Collect all active ancestors of `target` (including `target`) up to `root` whose
/// `focus_scope().restore_focus` is `true`, ordered outermost -> innermost.
fn restore_scopes_of(tree: &Tree, root: NodeId, target: NodeId) -> SmallVec<[NodeId; 4]> {
    let mut scopes = SmallVec::new();
    for id in active_ancestors(tree, target) {
        if is_restore_scope_enabled(tree, id) {
            scopes.push(id);
        }
        if id == root {
            break;
        }
    }
    scopes.reverse();
    scopes
}

/// Find the first focusable strict descendant of `container` in DFS pre-order, preferring the
/// first `TabStop` and falling back to the first `Focusable`. Skips non-active nodes, nested
/// `Window` nodes, and detached layer portals.
fn first_focusable_descendant(tree: &Tree, container: NodeId) -> Option<NodeId> {
    fn visit(tree: &Tree, id: NodeId, first_focusable: &mut Option<NodeId>) -> Option<NodeId> {
        let node = tree.node_ref(id)?;
        if !node.is_active() || node.is_window() || node.is_detached_layer() {
            return None;
        }
        match node.body().focus_policy() {
            FocusPolicy::TabStop => return Some(id),
            FocusPolicy::Focusable => {
                first_focusable.get_or_insert(id);
            }
            FocusPolicy::None | FocusPolicy::Delegate => {}
        }
        for child in node.body().child_ids() {
            if let Some(tab_stop) = visit(tree, child, first_focusable) {
                return Some(tab_stop);
            }
        }
        None
    }

    let container_node = tree.node_ref(container)?;
    if !container_node.is_active() || container_node.is_window() {
        return None;
    }
    let mut first_focusable = None;
    for child in container_node.body().child_ids() {
        if let Some(tab_stop) = visit(tree, child, &mut first_focusable) {
            return Some(tab_stop);
        }
    }
    first_focusable
}

fn resolve_focus_target_or_delegate(
    tree: &Tree,
    root: NodeId,
    id: NodeId,
) -> Option<Vec<NodeId>> {
    let node = tree.node_ref(id)?;
    match node.body().focus_policy() {
        FocusPolicy::Focusable | FocusPolicy::TabStop => active_visual_path(tree, root, id),
        FocusPolicy::Delegate => {
            let target = first_focusable_descendant(tree, id)?;
            active_visual_path(tree, root, target)
        }
        FocusPolicy::None => None,
    }
}

fn resolve_focus_within(tree: &Tree, root: NodeId, container: NodeId) -> Option<Vec<NodeId>> {
    if let Some(target) = first_focusable_descendant(tree, container) {
        return active_visual_path(tree, root, target);
    }
    valid_focus_path(tree, root, container)
}

fn find_node_by_handle(tree: &Tree, root: NodeId, handle: FocusHandle) -> Option<NodeId> {
    fn visit(tree: &Tree, id: NodeId, handle: FocusHandle) -> Option<NodeId> {
        let node = tree.node_ref(id)?;
        if !node.is_active() || node.is_window() {
            return None;
        }
        if node.body().focus_handle() == Some(handle) {
            return Some(id);
        }
        for child in node.body().child_ids() {
            if let Some(found) = visit(tree, child, handle) {
                return Some(found);
            }
        }
        None
    }

    visit(tree, root, handle)
}

fn resolve_focus_for_handle(
    tree: &Tree,
    root: NodeId,
    handle: FocusHandle,
) -> Option<Vec<NodeId>> {
    let id = find_node_by_handle(tree, root, handle)?;
    if let Some(path) = valid_focus_path(tree, root, id) {
        return Some(path);
    }
    let target = first_focusable_descendant(tree, id)?;
    active_visual_path(tree, root, target)
}

fn resolve_focus_from_hit_path(
    tree: &Tree,
    root: NodeId,
    hit_path: &[NodeId],
) -> Option<Vec<NodeId>> {
    for (idx, &id) in hit_path.iter().enumerate().rev() {
        let Some(node) = tree.node_ref(id) else {
            continue;
        };
        match node.body().focus_policy() {
            FocusPolicy::Focusable | FocusPolicy::TabStop => {
                return Some(hit_path[..=idx].to_vec());
            }
            FocusPolicy::Delegate => {
                if let Some(target) = first_focusable_descendant(tree, id)
                    && let Some(path) = active_visual_path(tree, root, target)
                {
                    return Some(path);
                }
            }
            FocusPolicy::None => {}
        }
    }
    None
}

fn nearest_trap_ancestor(tree: &Tree, root: NodeId, target: NodeId) -> Option<NodeId> {
    for id in active_ancestors(tree, target) {
        if tree
            .node_ref(id)
            .is_some_and(|node| node.body().focus_scope().trap)
        {
            return Some(id);
        }
        if id == root {
            break;
        }
    }
    None
}

fn find_frontmost_trap_in_visual_subtree(tree: &Tree, id: NodeId) -> Option<NodeId> {
    let node = tree.node_ref(id)?;
    if !node.is_active() || node.is_window() || node.is_detached_layer() {
        return None;
    }
    let body = node.body();
    for index in (0..body.child_count()).rev() {
        let child = body.child_id_at_z_order_index(index);
        if let Some(found) = find_frontmost_trap_in_visual_subtree(tree, child) {
            return Some(found);
        }
    }
    body.focus_scope().trap.then_some(id)
}

/// Find the frontmost active `FocusScope { trap: true, .. }` in reverse paint order
/// (`Overlay` portals last-to-first -> `Default` -> `Background` portals last-to-first).
fn frontmost_trap_scope(tree: &Tree, root: NodeId) -> Option<NodeId> {
    let portals = collect_active_portals(tree, root);
    for &portal_id in portals.overlay.iter().rev() {
        if let Some(portal) = tree.node_ref(portal_id) {
            for content_id in portal.body().child_ids().rev() {
                if let Some(found) = find_frontmost_trap_in_visual_subtree(tree, content_id) {
                    return Some(found);
                }
            }
        }
    }
    if let Some(found) = find_frontmost_trap_in_visual_subtree(tree, root) {
        return Some(found);
    }
    for &portal_id in portals.background.iter().rev() {
        if let Some(portal) = tree.node_ref(portal_id) {
            for content_id in portal.body().child_ids().rev() {
                if let Some(found) = find_frontmost_trap_in_visual_subtree(tree, content_id) {
                    return Some(found);
                }
            }
        }
    }
    None
}

fn resolve_tab_scope(tree: &Tree, root: NodeId, current: Option<NodeId>) -> NodeId {
    if let Some(target) = current
        && let Some(trap) = nearest_trap_ancestor(tree, root, target)
    {
        return trap;
    }
    frontmost_trap_scope(tree, root).unwrap_or(root)
}

/// While an IME composition is active, suppress `KeyDown` (`Pressed` / `LongPressed`)
/// dispatch and Tab navigation while still allowing `KeyUp` (`Released`) and
/// `ModifiersChanged` through.
fn should_suppress_key_during_composition(is_composing: bool, key_input: &KeyInput) -> bool {
    is_composing
        && matches!(
            key_input.state,
            ElementState::Pressed(_) | ElementState::LongPressed(_)
        )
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
        for child in node.body().child_ids() {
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
fn next_tab_stop(
    stops: &[NodeId],
    current_focus: Option<NodeId>,
    backward: bool,
) -> Option<NodeId> {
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

fn transform_rect_aabb(world: &Matrix4<f32>, rect: ImeConfig) -> Option<ImeConfig> {
    let x0 = rect.position[0];
    let y0 = rect.position[1];
    let x1 = x0 + rect.size[0];
    let y1 = y0 + rect.size[1];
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
    Some(ImeConfig {
        position: [min_x, min_y],
        size: [max_x - min_x, max_y - min_y],
    })
}
