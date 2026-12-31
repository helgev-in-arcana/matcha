//! Pointer, hover/press, capture state machine, mouse dispatch, and declarative cursor resolution.

use std::cmp::Reverse;

use matcha_window::event::device_event::{
    DeviceEvent, ElementState, MouseInput, MouseLogicalButton, MouseRay,
};
use matcha_window::window::CursorIcon;
use smallvec::SmallVec;

use super::routing::{
    ActivePortals, InputPhase, active_node, active_visual_path, collect_active_portals,
    deliver_direct, diff_and_notify_path, dispatch_normal_path, hit_test_path,
    is_live_active_in_subtree, notify_if_present, path_layer,
};
use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::layer::{DepthSettings, Layer};
use crate::metrics::Bounds;
use crate::tree::Tree;
use crate::tree::node::UiNode;
use crate::widget::input::{InputEffect, PointerCapture, WidgetEvent};
use crate::widget::lifecycle::Dirty;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
enum PointerPosition {
    #[default]
    Unknown,
    Inside(MouseRay),
    /// Retained across `MouseInput::Left` only while a capture is active.
    OutsideLastKnown(MouseRay),
}

impl PointerPosition {
    fn inside(self) -> Option<MouseRay> {
        match self {
            Self::Inside(ray) => Some(ray),
            Self::Unknown | Self::OutsideLastKnown(_) => None,
        }
    }

    fn last_known(self) -> Option<MouseRay> {
        match self {
            Self::Inside(ray) | Self::OutsideLastKnown(ray) => Some(ray),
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

    fn front_to_back(&self, tree: &Tree, root: NodeId) -> SmallVec<[NodeId; 4]> {
        let mut holders = SmallVec::from_slice(self.holders());
        if holders.len() > 1 {
            let portals = collect_active_portals(tree, root);
            // Overlay before content before background, later portals first,
            // and descendants before ancestors.
            holders.sort_by_cached_key(|&id| Reverse(paint_order_key(tree, root, &portals, id)));
        }
        holders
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
    ) -> InputEffect {
        let shared = self.front_to_back(tree, root);
        let mut input_captures = SmallVec::<[_; 8]>::new();
        let mut preview_captures = SmallVec::<[_; 2]>::new();
        let mut result =
            dispatch_normal_path(tree, hit_path, event, ctx, |id, phase, lease| match phase {
                InputPhase::Bubble => input_captures.push((id, lease)),
                InputPhase::Preview if lease != PointerCapture::None => {
                    preview_captures.push((id, lease))
                }
                InputPhase::Preview => {}
            });
        let normal_count = input_captures.len();
        for &id in &shared {
            if !input_captures[..normal_count]
                .iter()
                .any(|&(delivered, _)| delivered == id)
                && let Some(response) = deliver_direct(tree, root, id, event, ctx)
            {
                result.dirty |= response.dirty;
                input_captures.push((id, response.capture));
            }
        }
        for (id, capture) in preview_captures.into_iter().rev() {
            if !input_captures.iter().any(|&(delivered, _)| delivered == id) {
                input_captures.push((id, capture));
            }
        }
        result.dirty |= self.apply_responses(tree, &shared, &input_captures, ctx);
        result
    }

    fn apply_responses(
        &mut self,
        tree: &mut Tree,
        shared_before: &[NodeId],
        responses: &[(NodeId, PointerCapture)],
        ctx: &mut Context,
    ) -> Dirty {
        if let Some(&(winner, _)) = responses
            .iter()
            .find(|&&(_, capture)| capture == PointerCapture::Exclusive)
        {
            let mut update = Dirty::empty();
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
        Dirty::empty()
    }
}

#[derive(Clone, Copy)]
enum ButtonTransition {
    Pressed(MouseLogicalButton),
    Released(MouseLogicalButton),
}

#[derive(Clone, Copy)]
pub(super) struct PointerEvent<'a> {
    ray: MouseRay,
    // Retain the original ray for re-testing a stationary pointer after a range change.
    source: MouseRay,
    depth: DepthSettings,
    button: Option<ButtonTransition>,
    raw: &'a DeviceEvent,
}

#[derive(Clone, Copy)]
pub(super) enum MouseAction<'a> {
    Left,
    Scroll(MouseRay, &'a DeviceEvent, DepthSettings),
    Pointer(PointerEvent<'a>),
}

impl<'a> MouseAction<'a> {
    pub fn classify(
        event: &'a DeviceEvent,
        mouse_subevent: Option<MouseInput>,
        source: Option<MouseRay>,
        depth: DepthSettings,
    ) -> Option<Self> {
        if matches!(mouse_subevent, Some(MouseInput::Left)) {
            return Some(MouseAction::Left);
        }
        let ray = event.mouse_ray()?;
        if matches!(
            mouse_subevent,
            Some(MouseInput::Scroll { .. } | MouseInput::ScrollRaw { .. })
        ) {
            return Some(MouseAction::Scroll(ray, event, depth));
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
        Some(MouseAction::Pointer(PointerEvent {
            ray,
            source: source?,
            depth,
            button,
            raw: event,
        }))
    }
}

#[derive(Default)]
pub(super) struct PointerState {
    position: PointerPosition,
    hover_path: Vec<NodeId>,
    pressed_path: Vec<NodeId>,
    pressed_buttons: SmallVec<[MouseLogicalButton; 4]>,
    capture: CaptureState,
}

impl PointerState {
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
            PointerPosition::Inside(ray) | PointerPosition::OutsideLastKnown(ray)
                if !self.capture.holders().is_empty() =>
            {
                PointerPosition::OutsideLastKnown(ray)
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
        new_path: Vec<NodeId>,
        ctx: &mut Context,
    ) -> Dirty {
        let old_path = std::mem::replace(&mut self.hover_path, new_path);
        diff_and_notify_path(
            tree,
            &old_path,
            &self.hover_path,
            WidgetEvent::HoverChanged,
            ctx,
        )
    }

    fn sync_pressed_path(
        &mut self,
        tree: &mut Tree,
        new_path: Vec<NodeId>,
        ctx: &mut Context,
    ) -> Dirty {
        let old_path = std::mem::replace(&mut self.pressed_path, new_path);
        diff_and_notify_path(
            tree,
            &old_path,
            &self.pressed_path,
            WidgetEvent::PressedChanged,
            ctx,
        )
    }

    fn prune_hover_path(&mut self, tree: &mut Tree, root: NodeId, ctx: &mut Context) -> Dirty {
        let valid_len = active_prefix_len(tree, root, &self.hover_path);
        if valid_len == self.hover_path.len() {
            return Dirty::empty();
        }
        let new_path = self.hover_path[..valid_len].to_vec();
        self.sync_hover_path(tree, new_path, ctx)
    }

    pub fn prune_and_validate(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        ctx: &mut Context,
    ) -> Dirty {
        let mut update = Dirty::empty();
        self.capture.retain(|id| {
            let active = is_live_active_in_subtree(tree, root, id);
            if !active {
                update |= notify_if_present(tree, id, WidgetEvent::CaptureLost, ctx);
            }
            active
        });
        if active_prefix_len(tree, root, &self.pressed_path) < self.pressed_path.len() {
            update |= self.sync_pressed_path(tree, Vec::new(), ctx);
        }
        update
    }

    pub fn sync_hover(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        depth: DepthSettings,
        ctx: &mut Context,
    ) -> Dirty {
        if self.capture.exclusive().is_none() {
            let hit_path = self
                .position
                .inside()
                .map(|pos| {
                    hit_test_path(
                        tree,
                        root,
                        if ctx.cameras.is_some() {
                            pos
                        } else {
                            depth.ray(pos)
                        },
                        depth,
                        ctx,
                    )
                })
                .unwrap_or_default();
            self.sync_hover_path(tree, hit_path, ctx)
        } else {
            self.prune_hover_path(tree, root, ctx)
        }
    }

    pub fn handle_mouse(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        action: MouseAction<'_>,
        ctx: &mut Context,
        on_primary_press: impl FnOnce(&mut Tree, &[NodeId], &mut Context) -> Dirty,
    ) -> InputEffect {
        match action {
            MouseAction::Left => {
                self.mark_pointer_left();
                let update = if self.capture.exclusive().is_none() {
                    self.sync_hover_path(tree, Vec::new(), ctx)
                } else {
                    Dirty::empty()
                };
                InputEffect {
                    dirty: update,
                    ..InputEffect::default()
                }
            }
            MouseAction::Scroll(ray, event, depth) => {
                // Scroll always routes through normal hit-testing and never touches capture leases.
                let ids = hit_test_path(tree, root, ray, depth, ctx);
                dispatch_normal_path(tree, &ids, event, ctx, |_, _, _| {})
            }
            MouseAction::Pointer(pointer_event) => {
                self.position = PointerPosition::Inside(pointer_event.source);
                let mut result = if let Some(cap_id) = self.capture.exclusive() {
                    self.handle_exclusive_capture(tree, root, cap_id, pointer_event, ctx)
                } else {
                    self.handle_normal_pointer(tree, root, pointer_event, ctx, on_primary_press)
                };
                if let Some(ButtonTransition::Released(released)) = pointer_event.button
                    && self.record_button_released(released)
                {
                    result.dirty |= self.sync_pressed_path(tree, Vec::new(), ctx);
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
    ) -> InputEffect {
        let mut result = InputEffect::default();
        // Exclusive capture: bypass normal hit-test and hover updates for other widgets.
        if let Some(ButtonTransition::Pressed(pressed)) = event.button {
            self.record_button_pressed(pressed);
            if self.pressed_path.is_empty()
                && let Some(path) = active_visual_path(tree, root, cap_id)
            {
                result.dirty |= self.sync_pressed_path(tree, path, ctx);
            }
        }
        if let Some(response) = deliver_direct(tree, root, cap_id, event.raw, ctx) {
            result.dirty |= response.dirty;
            self.capture = match response.capture {
                PointerCapture::Exclusive => CaptureState::Exclusive(cap_id),
                PointerCapture::Shared => CaptureState::Shared(vec![cap_id]),
                PointerCapture::None => CaptureState::default(),
            };
        }
        if self.capture.exclusive().is_none() {
            let hit_path = hit_test_path(tree, root, event.ray, event.depth, ctx);
            result.dirty |= self.sync_hover_path(tree, hit_path, ctx);
        }
        result
    }

    fn handle_normal_pointer(
        &mut self,
        tree: &mut Tree,
        root: NodeId,
        event: PointerEvent<'_>,
        ctx: &mut Context,
        on_primary_press: impl FnOnce(&mut Tree, &[NodeId], &mut Context) -> Dirty,
    ) -> InputEffect {
        let hit_path = hit_test_path(tree, root, event.ray, event.depth, ctx);
        let mut update = self.sync_hover_path(tree, hit_path, ctx);
        if let Some(ButtonTransition::Pressed(pressed)) = event.button {
            self.record_button_pressed(pressed);
            if self.pressed_path.is_empty() && !self.hover_path.is_empty() {
                update |= self.sync_pressed_path(tree, self.hover_path.clone(), ctx);
            }
            if pressed == MouseLogicalButton::Primary {
                update |= on_primary_press(tree, &self.hover_path, ctx);
            }
        }

        let mut result = self
            .capture
            .dispatch_with_shared_captures(tree, root, &self.hover_path, event.raw, ctx);
        result.dirty |= update;
        result
    }

    pub fn clear_on_window_focus_lost(&mut self, tree: &mut Tree, ctx: &mut Context) -> Dirty {
        let mut update = Dirty::empty();
        for &cap_id in std::mem::take(&mut self.capture).holders() {
            update |= notify_if_present(tree, cap_id, WidgetEvent::CaptureLost, ctx);
        }
        self.pressed_buttons.clear();
        update |= self.sync_pressed_path(tree, Vec::new(), ctx);
        update |= self.sync_hover_path(tree, Vec::new(), ctx);
        self.position = PointerPosition::Unknown;
        update
    }

    pub fn resolve_cursor(
        &self,
        tree: &Tree,
        root: NodeId,
        depth: DepthSettings,
        ctx: &mut Context,
    ) -> CursorIcon {
        match &self.capture {
            CaptureState::Exclusive(cap_id) => self
                .position
                .last_known()
                .and_then(|pos| {
                    let path = active_visual_path(tree, root, *cap_id)?;
                    query_cursor_along_path(tree, &path, pos, depth, ctx)
                })
                .unwrap_or(CursorIcon::Default),
            CaptureState::Shared(_) => {
                let hover_icon = self.position.inside().and_then(|pos| {
                    query_cursor_along_path(tree, &self.hover_path, pos, depth, ctx)
                });
                hover_icon
                    .or_else(|| {
                        let pos = self.position.last_known()?;
                        self.capture
                            .front_to_back(tree, root)
                            .into_iter()
                            .find_map(|cap_id| {
                                query_cursor_for_node(tree, root, cap_id, pos, depth, ctx)
                            })
                    })
                    .unwrap_or(CursorIcon::Default)
            }
        }
    }
}

// Each live parent already establishes membership in the active window.
// Recheck ancestry at the visual root (possibly a portal) or after relinking.
fn active_prefix_len(tree: &Tree, root: NodeId, path: &[NodeId]) -> usize {
    let mut previous = None;
    for (index, &id) in path.iter().enumerate() {
        let Some(node) = active_node(tree, id) else {
            return index;
        };
        if id != root
            && (previous.is_none() || node.parent() != previous)
            && !is_live_active_in_subtree(tree, root, id)
        {
            return index;
        }
        previous = Some(id);
    }
    path.len()
}

fn paint_order_key(
    tree: &Tree,
    root: NodeId,
    portals: &ActivePortals,
    id: NodeId,
) -> (Layer, usize, SmallVec<[usize; 8]>) {
    let mut local_path = SmallVec::new();
    let mut current = id;
    let mut portal_order = (Layer::Default, 0);
    while current != root {
        let Some(parent_id) = tree.node_ref(current).and_then(UiNode::parent) else {
            break;
        };
        let Some(parent) = tree.node_ref(parent_id) else {
            break;
        };
        if let Some(layer) = parent.detached_layer() {
            if let Some(rank) = parent.child_ids().position(|child| child == current) {
                local_path.push(rank);
            }
            portal_order = portals.paint_order(layer, parent_id);
            break;
        }
        if let Some(rank) = parent.child_ids_in_z_order().position(|id| id == current) {
            local_path.push(rank);
        }
        current = parent_id;
    }
    local_path.reverse();
    let (layer, order) = portal_order;
    (layer, order, local_path)
}

/// Map a root-local ray down a root-to-node chain, yielding each node's local coordinates.
fn local_rays_along_path<'a>(
    tree: &'a Tree,
    nodes: &'a [NodeId],
    root_ray: MouseRay,
) -> impl Iterator<Item = (NodeId, Bounds, MouseRay)> + 'a {
    nodes.iter().scan(root_ray, |ray, &id| {
        let placement = tree.node_ref(id)?.placement()?;
        *ray = placement.local_ray(*ray)?;
        Some((id, placement.bounds(), *ray))
    })
}

fn cursor_ray(
    tree: &Tree,
    path: &[NodeId],
    pos: MouseRay,
    depth: DepthSettings,
    ctx: &Context,
) -> Option<MouseRay> {
    match ctx.cameras {
        Some(c) => c.get(path_layer(tree, path)).ray(pos),
        None => Some(depth.ray(pos)),
    }
}

fn query_cursor_along_path(
    tree: &Tree,
    nodes: &[NodeId],
    root_ray: MouseRay,
    depth: DepthSettings,
    ctx: &mut Context,
) -> Option<CursorIcon> {
    let &first = nodes.first()?;
    let root_ray = cursor_ray(tree, nodes, root_ray, depth, ctx)?;
    let mut scope = ctx.inherited_scope().resolve_in_window(tree, first);
    let mut mapped = Vec::with_capacity(nodes.len());
    for (id, bounds, ray) in local_rays_along_path(tree, nodes, root_ray) {
        let node_scope = scope.clone();
        if let Some(node) = tree.node_ref(id) {
            scope = scope.push_if_provided(node.provided_value());
        }
        mapped.push((id, bounds, ray, node_scope));
    }
    mapped
        .into_iter()
        .rev()
        .find_map(|(id, bounds, ray, node_scope)| {
            let node = tree.node_ref(id)?;
            let mut scoped = ctx.unobserved().with_inherited(node_scope);
            node.body().widget().cursor(bounds, ray, &mut scoped)
        })
}

fn query_cursor_for_node(
    tree: &Tree,
    root: NodeId,
    id: NodeId,
    root_ray: MouseRay,
    depth: DepthSettings,
    ctx: &mut Context,
) -> Option<CursorIcon> {
    let path = active_visual_path(tree, root, id)?;
    let root_ray = cursor_ray(tree, &path, root_ray, depth, ctx)?;
    let (mapped, bounds, ray) = local_rays_along_path(tree, &path, root_ray).last()?;
    if mapped != id {
        return None;
    }
    let inherited = ctx.inherited_scope().resolve_in_window(tree, id);
    let mut scoped = ctx.unobserved().with_inherited(inherited);
    tree.node_ref(id)?
        .body()
        .widget()
        .cursor(bounds, ray, &mut scoped)
}
