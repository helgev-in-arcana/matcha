//! Node identity, placement, state, and cache invariants.

use std::any::TypeId;

use nalgebra::Matrix4;

use super::caches::{CompactDraw, NodeCaches};
use super::mount::{AnyWidget, NodeBody};
use crate::arena::Id as NodeId;
use crate::env::{PositionBits, ReadDeps};
use crate::layer::DetachedLayer;
use crate::metrics::{Bounds, Position};
use crate::provide::ProvidedValue;
use crate::widget::MouseRay;
use crate::widget::draw::Draw;
use crate::widget::lifecycle::{Dirty, WidgetState};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeKind {
    Widget,
    Window,
    Layer(DetachedLayer),
}

/// Identity of a node among its siblings, used to match a new view against the old children.
///
/// - `Key`: the view returned an explicit key. Matched by key alone, regardless of type; if the
///   type changed, the slot is rebuilt with an incremented generation (a new `NodeId`) and keeps
///   the candidates for its own children.
/// - `Type`: no explicit key. Matched by type, in order of appearance among same-typed siblings.
///
/// The two variants never collide, so keyed and unkeyed siblings are matched independently.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UiKey {
    Key(u64),
    Type(TypeId),
}

#[derive(Clone, Copy)]
pub struct Placement {
    position: Position,
    // Parent-local -> child-local. None means the relative affine is singular.
    affine_inverse: Option<Matrix4<f32>>,
}

impl Placement {
    pub fn new(position: Position, previous: Option<Self>) -> Self {
        let affine_inverse = match previous {
            Some(old) if old.position.affine == position.affine => old.affine_inverse,
            _ => position.affine.try_inverse(),
        };
        Self {
            position,
            affine_inverse,
        }
    }

    pub fn bounds(self) -> Bounds {
        self.position.bounds
    }

    pub fn affine(self) -> Matrix4<f32> {
        self.position.affine
    }

    pub fn local_ray(&self, ray: MouseRay) -> Option<MouseRay> {
        ray.transformed(self.affine_inverse()?)
    }

    pub fn affine_inverse(&self) -> Option<&Matrix4<f32>> {
        self.affine_inverse.as_ref()
    }
}

pub struct UiNode {
    // identity
    label: Option<String>,
    key: UiKey,

    // tree
    parent: Option<NodeId>,
    kind: NodeKind,
    state: WidgetState,
    window: Option<matcha_window::window::WindowId>,

    // Current placement assigned by the parent, independent of layout cache validity.
    placement: Option<Placement>,

    caches: NodeCaches,

    // Taken during recursive callbacks to borrow the child links independently of the arena.
    body: Option<NodeBody>,
}

impl UiNode {
    pub fn new(
        label: Option<String>,
        key: UiKey,
        parent: Option<NodeId>,
        kind: NodeKind,
        allow_transitions: bool,
        body: NodeBody,
    ) -> Self {
        Self {
            label,
            key,
            parent,
            kind,
            state: WidgetState {
                declared: true,
                active: !allow_transitions || kind == NodeKind::Window,
            },
            window: None,
            placement: None,
            caches: NodeCaches::default(),
            body: Some(body),
        }
    }

    pub fn key(&self) -> UiKey {
        self.key
    }

    pub fn parent(&self) -> Option<NodeId> {
        self.parent
    }

    pub fn reparent(&mut self, parent: NodeId) {
        self.parent = Some(parent);
    }

    pub fn window(&self) -> Option<matcha_window::window::WindowId> {
        self.window
    }

    /// Update the enclosing native window and return whether it changed.
    pub fn set_window(&mut self, window: Option<matcha_window::window::WindowId>) -> bool {
        let changed = self.window != window;
        self.window = window;
        changed
    }

    /// Windows and detached layers start a fresh coordinate space for their content.
    pub fn starts_layout_scope(&self) -> bool {
        self.kind != NodeKind::Widget
    }

    pub fn is_window(&self) -> bool {
        self.kind == NodeKind::Window
    }

    pub fn detached_layer(&self) -> Option<DetachedLayer> {
        match self.kind {
            NodeKind::Layer(layer) => Some(layer),
            NodeKind::Widget | NodeKind::Window => None,
        }
    }

    pub fn is_detached_layer(&self) -> bool {
        matches!(self.kind, NodeKind::Layer(_))
    }

    /// Whether this node participates in its logical parent's `MeasureChildren` / `Children`.
    pub fn participates_in_parent_layout(&self) -> bool {
        self.is_participating() && !self.is_detached_layer()
    }

    pub fn state(&self) -> WidgetState {
        self.state
    }

    pub fn is_participating(&self) -> bool {
        self.state.active
    }

    pub fn accepts_input(&self) -> bool {
        self.state.declared && self.state.active
    }

    pub fn is_exiting(&self) -> bool {
        !self.state.declared
    }

    pub fn set_identity(&mut self, label: Option<&str>, key: UiKey) {
        if self.label.as_deref() != label {
            self.label = label.map(str::to_owned);
        }
        self.key = key;
    }

    pub fn redeclare(&mut self, allow_transitions: bool) {
        self.state.declared = true;
        // A reused child outside a visual scope cannot wait for entry.
        // A deferred native window resumes in its enclosing poll.
        if !allow_transitions && !self.is_window() {
            self.state.active = true;
        }
    }

    pub fn mark_exiting(&mut self) {
        self.state.declared = false;
    }

    pub fn set_active(&mut self, active: bool) {
        self.state.active = active;
    }

    pub fn placement(&self) -> Option<Placement> {
        self.placement
    }

    pub fn set_placement(&mut self, position: Position) {
        if self
            .placement
            .is_none_or(|old| old.bounds() != position.bounds)
        {
            self.caches.invalidate(Dirty::RENDER);
        }
        self.placement = Some(Placement::new(position, self.placement));
    }

    pub fn current_placement(&self) -> Option<Placement> {
        self.placement
            .filter(|placement| self.caches.has_layout_for(placement.bounds()))
    }

    pub fn caches(&self) -> &NodeCaches {
        &self.caches
    }

    pub fn caches_mut(&mut self) -> &mut NodeCaches {
        &mut self.caches
    }

    /// Children in declaration order, including detached portals.
    pub fn child_ids(&self) -> impl ExactSizeIterator<Item = NodeId> + DoubleEndedIterator + '_ {
        self.body().branch().child_ids()
    }

    /// Children in stable paint order. Input walks this iterator in reverse.
    pub fn child_ids_in_z_order(&self) -> impl DoubleEndedIterator<Item = NodeId> + '_ {
        let branch = self.body().branch();
        (0..branch.child_count()).map(|index| branch.child_id_at_z_order_index(index))
    }

    pub fn provided_value(&self) -> Option<ProvidedValue> {
        self.body
            .as_ref()
            .and_then(|body| body.branch().provided_value())
    }

    pub fn body(&self) -> &NodeBody {
        self.body.as_ref().expect("live node has a mounted body")
    }

    pub fn body_mut(&mut self) -> &mut NodeBody {
        self.body.as_mut().expect("live node has a mounted body")
    }

    pub fn take_body(&mut self) -> NodeBody {
        self.body
            .take()
            .expect("body must be restored after callbacks")
    }

    pub fn restore_body(&mut self, body: NodeBody) {
        debug_assert!(self.body.is_none());
        self.body = Some(body);
    }

    pub fn cached_or_render<E>(
        &mut self,
        bounds: Bounds,
        anchor_bits: Option<PositionBits>,
        render: impl FnOnce(&dyn AnyWidget, Bounds) -> Result<(Draw, ReadDeps), E>,
    ) -> Result<(&dyn AnyWidget, &CompactDraw), E> {
        let widget = self
            .body
            .as_ref()
            .expect("live node has a mounted body")
            .widget();
        self.caches
            .cached_or_render(anchor_bits, || render(widget, bounds))
            .map(|draw| (widget, draw))
    }

    #[cfg(test)]
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    #[cfg(test)]
    pub fn explicit_key(&self) -> Option<u64> {
        match self.key {
            UiKey::Key(key) => Some(key),
            UiKey::Type(_) => None,
        }
    }

    #[cfg(test)]
    pub fn has_key(&self, key: u64) -> bool {
        self.key == UiKey::Key(key)
    }
}
