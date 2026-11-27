//! Pointer, hover/active, capture state machine, mouse dispatch, and declarative cursor resolution.

use std::cmp::Ordering;

use matcha_window::event::device_event::{
    DeviceEvent, ElementState, MouseInput, MouseLogicalButton,
};
use matcha_window::window::CursorIcon;
use smallvec::SmallVec;

use super::routing::{
    NormalDispatch, active_ancestor_path, deliver_direct, diff_and_notify_path,
    dispatch_normal_path, hit_test_path, is_live_active_in_subtree, notify_if_present,
};
use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::FrameEnv;
use crate::metrics::{Bounds, Point};
use crate::services::platform::{PlatformState, SharedServices};
use crate::tree::Tree;
use crate::widget::input::{InputPropagation, InputResult, PointerCapture, WidgetEvent};
use crate::widget::lifecycle::UpdateResult;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
enum PointerPosition {
    #[default]
    Unknown,
    Inside(Point),
    /// Retained across `MouseInput::Left` only while a capture is active.
    OutsideLastKnown(Point),
}

impl PointerPosition {
    fn inside(self) -> Option<Point> {
        match self {
            Self::Inside(point) => Some(point),
            Self::Unknown | Self::OutsideLastKnown(_) => None,
        }
    }

    fn last_known(self) -> Option<Point> {
        match self {
            Self::Inside(point) | Self::OutsideLastKnown(point) => Some(point),
            Self::Unknown => None,
        }
    }
}

#[derive(Default)]
enum CaptureState {
    #[default]
    None,
    Exclusive(NodeId),
    /// Invariant: non-empty, unique `NodeId`s.
    Shared(Vec<NodeId>),
}

impl CaptureState {
    fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    fn exclusive(&self) -> Option<NodeId> {
        match *self {
            Self::Exclusive(id) => Some(id),
            Self::None | Self::Shared(_) => None,
        }
    }

    fn shared_slice(&self) -> &[NodeId] {
        match self {
            Self::Shared(ids) => ids,
            Self::None | Self::Exclusive(_) => &[],
        }
    }

    fn add_shared(&mut self, id: NodeId) {
        match self {
            Self::None => *self = Self::Shared(vec![id]),
            Self::Shared(ids) => {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            Self::Exclusive(_) => {
                unreachable!("shared capture added while exclusive capture is active")
            }
        }
    }

    fn remove_shared(&mut self, id: NodeId) {
        if let Self::Shared(ids) = self {
            ids.retain(|&existing| existing != id);
            if ids.is_empty() {
                *self = Self::None;
            }
        }
    }

    fn set_exclusive(&mut self, id: NodeId) {
        *self = Self::Exclusive(id);
    }

    fn downgrade_exclusive_to_shared(&mut self, id: NodeId) {
        *self = Self::Shared(vec![id]);
    }

    fn clear_exclusive(&mut self) {
        if matches!(self, Self::Exclusive(_)) {
            *self = Self::None;
        }
    }

    fn drain_all(&mut self) -> SmallVec<[NodeId; 4]> {
        match std::mem::take(self) {
            Self::None => SmallVec::new(),
            Self::Exclusive(id) => SmallVec::from_elem(id, 1),
            Self::Shared(ids) => SmallVec::from_vec(ids),
        }
    }

    fn prune(&mut self, tree: &Tree, root: NodeId) -> SmallVec<[NodeId; 4]> {
        match self {
            Self::None => SmallVec::new(),
            Self::Exclusive(cap_id) => {
                let cap_id = *cap_id;
                if is_live_active_in_subtree(tree, root, cap_id) {
                    SmallVec::new()
                } else {
                    *self = Self::None;
                    SmallVec::from_elem(cap_id, 1)
                }
            }
            Self::Shared(ids) => {
                let mut dropped = SmallVec::new();
                ids.retain(|&cap_id| {
                    if is_live_active_in_subtree(tree, root, cap_id) {
                        true
                    } else {
                        dropped.push(cap_id);
                        false
                    }
                });
                if ids.is_empty() {
                    *self = Self::None;
                }
                dropped
            }
        }
    }
}

#[derive(Clone, Copy)]
enum ButtonTransition {
    Pressed(MouseLogicalButton),
    Released(MouseLogicalButton),
}

#[derive(Clone, Copy)]
struct PointerEvent<'a> {
    point: Point,
    button: Option<ButtonTransition>,
    raw: &'a DeviceEvent,
}

#[derive(Clone, Copy)]
enum MouseAction {
    Left,
    Scroll(Point),
    Pointer {
        point: Point,
        button: Option<ButtonTransition>,
    },
}

fn classify_mouse_event(
    event: &DeviceEvent,
    mouse_subevent: Option<MouseInput>,
) -> Option<MouseAction> {
    if matches!(mouse_subevent, Some(MouseInput::Left)) {
        return Some(MouseAction::Left);
    }
    let [x, y] = event.mouse_position()?;
    let point = Point { x, y, z: 0.0 };
    if matches!(
        mouse_subevent,
        Some(MouseInput::Scroll { .. } | MouseInput::ScrollRaw { .. })
    ) {
        return Some(MouseAction::Scroll(point));
    }
    let button = match mouse_subevent {
        Some(MouseInput::Click {
            click_state: ElementState::Pressed(_),
            button,
        }) => Some(ButtonTransition::Pressed(button)),
        Some(MouseInput::Click {
            click_state: ElementState::Released(_),
            button,
        }) => Some(ButtonTransition::Released(button)),
        _ => None,
    };
    Some(MouseAction::Pointer { point, button })
}

#[derive(Default)]
pub(super) struct PointerState {
    position: PointerPosition,
    hover_path: Vec<NodeId>,
    active_path: Vec<NodeId>,
    pressed_buttons: SmallVec<[MouseLogicalButton; 4]>,
    capture: CaptureState,
}

impl PointerState {
    pub fn has_mouse_action(event: &DeviceEvent, mouse_subevent: Option<MouseInput>) -> bool {
        classify_mouse_event(event, mouse_subevent).is_some()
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

    fn mark_pointer_left(&mut self) {
        self.position = match self.position {
            PointerPosition::Inside(point) | PointerPosition::OutsideLastKnown(point)
                if !self.capture.is_none() =>
            {
                PointerPosition::OutsideLastKnown(point)
            }
            _ => PointerPosition::Unknown,
        };
    }

    pub fn clear_outside_position_if_idle(&mut self) {
        if matches!(self.position, PointerPosition::OutsideLastKnown(_)) && self.capture.is_none() {
            self.position = PointerPosition::Unknown;
        }
    }

    fn sync_hover_path(
        &mut self,
        tree: &mut Tree,
        new_path: &[NodeId],
        ctx: &mut Context,
    ) -> UpdateResult {
        if self.hover_path == new_path {
            return UpdateResult::empty();
        }
        let old_path = std::mem::replace(&mut self.hover_path, new_path.to_vec());
        diff_and_notify_path(
            tree,
            &old_path,
            &self.hover_path,
            |presence| WidgetEvent::HoverChanged(presence.into_pointer()),
            ctx,
        )
    }

    fn sync_active_path(
        &mut self,
        tree: &mut Tree,
        new_path: &[NodeId],
        ctx: &mut Context,
    ) -> UpdateResult {
        if self.active_path == new_path {
            return UpdateResult::empty();
        }
        let old_path = std::mem::replace(&mut self.active_path, new_path.to_vec());
        diff_and_notify_path(
            tree,
            &old_path,
            &self.active_path,
            |presence| WidgetEvent::ActiveChanged(presence.into_pointer()),
            ctx,
        )
    }

    fn prune_hover_path(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        ctx: &mut Context,
    ) -> UpdateResult {
        let valid_len = self
            .hover_path
            .iter()
            .take_while(|&&id| is_live_active_in_subtree(tree, root, id))
            .count();
        if valid_len == self.hover_path.len() {
            return UpdateResult::empty();
        }
        let new_path = self.hover_path[..valid_len].to_vec();
        self.sync_hover_path(tree, &new_path, ctx)
    }

    pub fn prune_and_validate(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        ctx: &mut Context,
    ) -> UpdateResult {
        let mut update = UpdateResult::empty();
        for cap_id in self.capture.prune(tree, root) {
            update |= notify_if_present(tree, cap_id, WidgetEvent::CaptureLost, ctx);
        }
        if !self.active_path.is_empty()
            && !self
                .active_path
                .iter()
                .all(|&id| is_live_active_in_subtree(tree, root, id))
        {
            update |= self.sync_active_path(tree, &[], ctx);
        }
        update
    }

    pub fn sync_hover(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        ctx: &mut Context,
    ) -> UpdateResult {
        if self.capture.exclusive().is_none() {
            let hit_path = self
                .position
                .inside()
                .map(|pos| hit_test_path(tree, root, pos, ctx))
                .unwrap_or_default();
            self.sync_hover_path(tree, &hit_path, ctx)
        } else {
            self.prune_hover_path(tree, root, ctx)
        }
    }

    pub fn handle_mouse(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        event: &DeviceEvent,
        mouse_subevent: Option<MouseInput>,
        ctx: &mut Context,
        on_primary_press: impl FnOnce(&mut Tree, &[NodeId], &mut Context) -> UpdateResult,
    ) -> InputResult {
        let Some(action) = classify_mouse_event(event, mouse_subevent) else {
            return InputResult::default();
        };

        match action {
            MouseAction::Left => {
                self.mark_pointer_left();
                let update = if self.capture.exclusive().is_none() {
                    self.sync_hover_path(tree, &[], ctx)
                } else {
                    UpdateResult::empty()
                };
                InputResult {
                    update,
                    propagation: InputPropagation::Continue,
                    capture: PointerCapture::None,
                }
            }
            MouseAction::Scroll(point) => {
                // Scroll always routes through normal hit-testing and never touches capture leases.
                let mut result = InputResult::default();
                let ids = hit_test_path(tree, root, point, ctx);
                if !ids.is_empty() {
                    let dispatched = dispatch_normal_path(tree, &ids, event, ctx);
                    result.update |= dispatched.result.update;
                    result.propagation = dispatched.result.propagation;
                }
                result
            }
            MouseAction::Pointer { point, button } => {
                self.position = PointerPosition::Inside(point);
                let pointer_event = PointerEvent {
                    point,
                    button,
                    raw: event,
                };
                let mut result = if let Some(cap_id) = self.capture.exclusive() {
                    self.handle_exclusive_capture(tree, root, cap_id, pointer_event, ctx)
                } else {
                    self.handle_normal_pointer(tree, root, pointer_event, ctx, on_primary_press)
                };
                if let Some(ButtonTransition::Released(released)) = button
                    && self.record_button_released(released)
                {
                    result.update |= self.sync_active_path(tree, &[], ctx);
                }
                result
            }
        }
    }

    fn handle_exclusive_capture(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        cap_id: NodeId,
        event: PointerEvent<'_>,
        ctx: &mut Context,
    ) -> InputResult {
        let mut result = InputResult::default();
        // Exclusive capture: bypass normal hit-test and hover updates for other widgets.
        if let Some(ButtonTransition::Pressed(pressed)) = event.button {
            self.record_button_pressed(pressed);
            if self.active_path.is_empty()
                && let Some(path) = active_ancestor_path(tree, root, cap_id)
            {
                result.update |= self.sync_active_path(tree, &path, ctx);
            }
        }
        if let Some(response) = deliver_direct(tree, root, cap_id, event.raw, ctx) {
            result.update |= response.update;
            match response.capture {
                PointerCapture::Exclusive => {}
                PointerCapture::Shared => self.capture.downgrade_exclusive_to_shared(cap_id),
                PointerCapture::None => self.capture.clear_exclusive(),
            }
        }
        if self.capture.exclusive().is_none() {
            let hit_path = hit_test_path(tree, root, event.point, ctx);
            result.update |= self.sync_hover_path(tree, &hit_path, ctx);
        }
        result
    }

    fn handle_normal_pointer(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        event: PointerEvent<'_>,
        ctx: &mut Context,
        on_primary_press: impl FnOnce(&mut Tree, &[NodeId], &mut Context) -> UpdateResult,
    ) -> InputResult {
        let mut result = InputResult::default();
        let hit_path = hit_test_path(tree, root, event.point, ctx);

        result.update |= self.sync_hover_path(tree, &hit_path, ctx);

        if let Some(ButtonTransition::Pressed(pressed)) = event.button {
            self.record_button_pressed(pressed);
            if self.active_path.is_empty() && !hit_path.is_empty() {
                result.update |= self.sync_active_path(tree, &hit_path, ctx);
            }
            if pressed == MouseLogicalButton::Primary {
                result.update |= on_primary_press(tree, &hit_path, ctx);
            }
        }

        let mut shared_before = self.capture.shared_slice().to_vec();
        sort_reverse_paint_order(tree, root, &mut shared_before);

        let dispatched = if hit_path.is_empty() {
            NormalDispatch::default()
        } else {
            dispatch_normal_path(tree, &hit_path, event.raw, ctx)
        };
        result.update |= dispatched.result.update;
        result.propagation = dispatched.result.propagation;

        let (shared_update, shared_responses) = dispatch_undelivered_shared_captures(
            tree,
            root,
            &shared_before,
            &dispatched.delivered_input,
            event.raw,
            ctx,
        );
        result.update |= shared_update;

        let capture_responses = merge_capture_responses(
            dispatched.input_captures,
            shared_responses,
            dispatched.preview_captures,
        );
        result.update |= self.apply_capture_updates(tree, &shared_before, &capture_responses, ctx);
        result
    }

    fn apply_capture_updates(
        &mut self,
        tree: &mut Tree,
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
            self.capture.set_exclusive(winner);
            return update;
        }

        for &(id, capture) in responses {
            match capture {
                PointerCapture::Shared => self.capture.add_shared(id),
                PointerCapture::None => self.capture.remove_shared(id),
                PointerCapture::Exclusive => unreachable!("handled above"),
            }
        }
        update
    }

    pub fn clear_on_window_focus_lost(&mut self, tree: &mut Tree, ctx: &mut Context) -> UpdateResult {
        let mut update = UpdateResult::empty();
        for cap_id in self.capture.drain_all() {
            update |= notify_if_present(tree, cap_id, WidgetEvent::CaptureLost, ctx);
        }
        self.pressed_buttons.clear();
        update |= self.sync_active_path(tree, &[], ctx);
        update |= self.sync_hover_path(tree, &[], ctx);
        self.position = PointerPosition::Unknown;
        update
    }

    pub fn resolve_cursor(
        &self,
        tree: &Tree,
        root: NodeId,
        env: FrameEnv,
        platform: &mut PlatformState,
        services: &mut SharedServices,
    ) -> CursorIcon {
        let icon = {
            let mut ctx = Context::new(env, Some(&*platform), services);
            match &self.capture {
                CaptureState::Exclusive(cap_id) => self
                    .position
                    .last_known()
                    .and_then(|pos| {
                        let path = active_ancestor_path(tree, root, *cap_id)?;
                        query_cursor_along_path(tree, &path, pos, &mut ctx)
                    })
                    .unwrap_or(CursorIcon::Default),
                CaptureState::None | CaptureState::Shared(_) => {
                    let hover_icon = self.position.inside().and_then(|pos| {
                        query_cursor_along_path(tree, &self.hover_path, pos, &mut ctx)
                    });
                    hover_icon
                        .or_else(|| {
                            let shared_slice = self.capture.shared_slice();
                            if shared_slice.is_empty() {
                                return None;
                            }
                            let pos = self.position.last_known()?;
                            let mut shared = shared_slice.to_vec();
                            sort_reverse_paint_order(tree, root, &mut shared);
                            shared.into_iter().find_map(|cap_id| {
                                query_cursor_for_node(tree, root, cap_id, pos, &mut ctx)
                            })
                        })
                        .unwrap_or(CursorIcon::Default)
                }
            }
        };
        platform.set_cursor_icon(icon);
        icon
    }
}

/// Combine capture responses without duplicates: normal `input()` (deepest-first),
/// then direct `Shared` `input()` responses, then preview-only fallback for nodes
/// whose `input()` did not run on this event.
fn merge_capture_responses(
    mut input_captures: Vec<(NodeId, PointerCapture)>,
    shared_responses: Vec<(NodeId, PointerCapture)>,
    preview_captures: Vec<(NodeId, PointerCapture)>,
) -> Vec<(NodeId, PointerCapture)> {
    input_captures.extend(shared_responses);
    for (id, capture) in preview_captures.into_iter().rev() {
        if !input_captures.iter().any(|&(seen, _)| seen == id) {
            input_captures.push((id, capture));
        }
    }
    input_captures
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
        if let Some(response) = deliver_direct(tree, root, cap_id, event, ctx) {
            update |= response.update;
            responses.push((cap_id, response.capture));
        }
    }
    (update, responses)
}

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

#[derive(PartialEq, Eq)]
struct ReversePaintKey(SmallVec<[usize; 8]>);

impl Ord for ReversePaintKey {
    fn cmp(&self, other: &Self) -> Ordering {
        for (za, zb) in self.0.iter().zip(other.0.iter()) {
            match zb.cmp(za) {
                Ordering::Equal => continue,
                non_eq => return non_eq,
            }
        }
        // Descendant is painted in front of its ancestor.
        other.0.len().cmp(&self.0.len())
    }
}

impl PartialOrd for ReversePaintKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn sort_reverse_paint_order(tree: &Tree, root: NodeId, nodes: &mut [NodeId]) {
    if nodes.len() <= 1 {
        return;
    }
    nodes.sort_by_cached_key(|&id| ReversePaintKey(z_order_path(tree, root, id)));
}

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

/// Fold a root-local point down a root-to-node chain without intermediate allocations.
fn local_point_for_path(
    tree: &Tree,
    nodes: &[NodeId],
    root_point: Point,
) -> Option<(Bounds, Point)> {
    let mut point = root_point;
    let mut last_bounds = None;
    for &id in nodes {
        let placement = tree.node_ref(id)?.placement()?;
        point = placement.local_point(point)?;
        last_bounds = Some(placement.bounds());
    }
    Some((last_bounds?, point))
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
    let path = active_ancestor_path(tree, root, id)?;
    let (bounds, point) = local_point_for_path(tree, &path, root_point)?;
    let mut scoped = ctx.unobserved();
    tree.node_ref(id)?.body().cursor(bounds, point, &mut scoped)
}
