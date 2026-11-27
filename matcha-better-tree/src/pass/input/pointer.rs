//! Pointer, hover/active, capture state machine, mouse dispatch, and declarative cursor resolution.

use std::cmp::Reverse;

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

enum CaptureState {
    Exclusive(NodeId),
    /// Unique holders. An empty list means nothing is captured.
    Shared(Vec<NodeId>),
}

impl Default for CaptureState {
    fn default() -> Self {
        Self::Shared(Vec::new())
    }
}

impl CaptureState {
    fn holders(&self) -> &[NodeId] {
        match self {
            Self::Exclusive(id) => std::slice::from_ref(id),
            Self::Shared(ids) => ids,
        }
    }

    fn exclusive(&self) -> Option<NodeId> {
        match *self {
            Self::Exclusive(id) => Some(id),
            Self::Shared(_) => None,
        }
    }

    fn retain(&mut self, mut keep: impl FnMut(NodeId) -> bool) {
        match self {
            Self::Shared(ids) => ids.retain(|&id| keep(id)),
            Self::Exclusive(id) if !keep(*id) => *self = Self::default(),
            Self::Exclusive(_) => {}
        }
    }

    /// Normal input wins over preview, even when it releases a lease. Shared holders
    /// outside the normal delivery receive direct input before any preview-only requests.
    fn dispatch_with_shared_captures(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        hit_path: &[NodeId],
        event: &DeviceEvent,
        ctx: &mut Context,
    ) -> InputResult {
        let mut shared = self.holders().to_vec();
        sort_reverse_paint_order(tree, root, &mut shared);
        let NormalDispatch {
            mut result,
            mut input_captures,
            preview_captures,
        } = dispatch_normal_path(tree, hit_path, event, ctx);
        let normal_count = input_captures.len();
        for &id in &shared {
            if !input_captures[..normal_count]
                .iter()
                .any(|&(delivered, _)| delivered == id)
                && let Some(response) = deliver_direct(tree, root, id, event, ctx)
            {
                result.update |= response.update;
                input_captures.push((id, response.capture));
            }
        }
        for (id, capture) in preview_captures.into_iter().rev() {
            if !input_captures.iter().any(|&(delivered, _)| delivered == id) {
                input_captures.push((id, capture));
            }
        }
        result.update |= self.apply_responses(tree, &shared, &input_captures, ctx);
        result
    }

    fn apply_responses(
        &mut self,
        tree: &mut Tree,
        shared_before: &[NodeId],
        responses: &[(NodeId, PointerCapture)],
        ctx: &mut Context,
    ) -> UpdateResult {
        if let Some(&(winner, _)) = responses
            .iter()
            .find(|&&(_, capture)| capture == PointerCapture::Exclusive)
        {
            let mut update = UpdateResult::empty();
            for &id in shared_before {
                if id != winner && !responses.contains(&(id, PointerCapture::None)) {
                    update |= notify_if_present(tree, id, WidgetEvent::CaptureLost, ctx);
                }
            }
            *self = Self::Exclusive(winner);
            return update;
        }

        let Self::Shared(holders) = self else {
            unreachable!("normal dispatch runs without exclusive capture");
        };
        for &(id, capture) in responses {
            match capture {
                PointerCapture::Shared if !holders.contains(&id) => holders.push(id),
                PointerCapture::Shared => {}
                PointerCapture::None => holders.retain(|&holder| holder != id),
                PointerCapture::Exclusive => unreachable!("exclusive winner handled above"),
            }
        }
        UpdateResult::empty()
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
                if !self.capture.holders().is_empty() =>
            {
                PointerPosition::OutsideLastKnown(point)
            }
            _ => PointerPosition::Unknown,
        };
    }

    pub fn clear_outside_position_if_idle(&mut self) {
        if matches!(self.position, PointerPosition::OutsideLastKnown(_))
            && self.capture.holders().is_empty()
        {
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
        self.capture.retain(|id| {
            let active = is_live_active_in_subtree(tree, root, id);
            if !active {
                update |= notify_if_present(tree, id, WidgetEvent::CaptureLost, ctx);
            }
            active
        });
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
            self.capture = match response.capture {
                PointerCapture::Exclusive => CaptureState::Exclusive(cap_id),
                PointerCapture::Shared => CaptureState::Shared(vec![cap_id]),
                PointerCapture::None => CaptureState::default(),
            };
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
        let hit_path = hit_test_path(tree, root, event.point, ctx);
        let mut update = self.sync_hover_path(tree, &hit_path, ctx);
        if let Some(ButtonTransition::Pressed(pressed)) = event.button {
            self.record_button_pressed(pressed);
            if self.active_path.is_empty() && !hit_path.is_empty() {
                update |= self.sync_active_path(tree, &hit_path, ctx);
            }
            if pressed == MouseLogicalButton::Primary {
                update |= on_primary_press(tree, &hit_path, ctx);
            }
        }

        let mut result = self
            .capture
            .dispatch_with_shared_captures(tree, root, &hit_path, event.raw, ctx);
        result.update |= update;
        result
    }

    pub fn clear_on_window_focus_lost(&mut self, tree: &mut Tree, ctx: &mut Context) -> UpdateResult {
        let mut update = UpdateResult::empty();
        for &cap_id in std::mem::take(&mut self.capture).holders() {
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
                CaptureState::Shared(holders) => {
                    let hover_icon = self.position.inside().and_then(|pos| {
                        query_cursor_along_path(tree, &self.hover_path, pos, &mut ctx)
                    });
                    hover_icon
                        .or_else(|| {
                            let pos = self.position.last_known()?;
                            let mut shared = holders.clone();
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

fn sort_reverse_paint_order(tree: &Tree, root: NodeId, nodes: &mut [NodeId]) {
    if nodes.len() <= 1 {
        return;
    }
    // Opposite of lexicographic path order puts descendants ahead of their ancestors.
    nodes.sort_by_cached_key(|&id| Reverse(z_order_path(tree, root, id)));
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
