//! Node identity, placement, phase, and cache invariants.

use std::any::TypeId;

use nalgebra::{Matrix4, Vector4};

use super::NodeId;
use super::cache::Cache;
use super::env::{EnvMask, GeometryEnvironment};
use super::mount::AnyWidget;
use super::render::RenderError;
use super::widget::{Draw, PollInfo, UpdateResult, WidgetPhase};
use crate::metrics::{Bounds, Constraints, Point, Position};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NodeKind {
    Widget,
    Window,
}

/// Identity of a node among its siblings, used to match a new view against the old children.
///
/// - `Key`: the view returned an explicit key. Matched by key alone, regardless of type; if the
///   type changed, the node is rebuilt in place and keeps its `NodeId` and the
///   candidates for its own children.
/// - `Type`: no explicit key. Matched by type, in order of appearance among same-typed siblings.
///
/// The two variants never collide, so keyed and unkeyed siblings are matched independently.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum UiKey {
    Key(u64),
    Type(TypeId),
}

#[derive(Clone, Copy)]
pub(super) struct Placement {
    bounds: Bounds,
    // Child-local -> parent-local.
    affine: Matrix4<f32>,
    // Parent-local -> child-local. None means the relative affine is singular.
    affine_inverse: Option<Matrix4<f32>>,
}

impl Placement {
    pub fn new(position: Position, previous: Option<Self>) -> Self {
        let affine_inverse = match previous {
            Some(old) if old.affine == position.affine => old.affine_inverse,
            _ => position.affine.try_inverse(),
        };
        Self {
            bounds: position.bounds,
            affine: position.affine,
            affine_inverse,
        }
    }

    pub fn bounds(self) -> Bounds {
        self.bounds
    }

    pub fn affine(self) -> Matrix4<f32> {
        self.affine
    }

    /// Map a parent-local point only when this placement has usable local coordinates.
    pub fn local_point(self, point: Point) -> Option<Point> {
        let local = self.affine_inverse? * Vector4::new(point.x, point.y, point.z, 1.0);
        [local.x, local.y, local.z]
            .iter()
            .all(|value| value.is_finite())
            .then_some(Point {
                x: local.x,
                y: local.y,
                z: local.z,
            })
    }

    #[cfg(test)]
    pub fn affine_inverse(self) -> Option<Matrix4<f32>> {
        self.affine_inverse
    }
}

bitflags::bitflags! {
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub(super) struct InvalidatedCaches: u8 {
        const MEASURE = 1 << 0;
        const LAYOUT = 1 << 1;
        const RENDER = 1 << 2;
    }
}

impl InvalidatedCaches {
    pub fn update_result(self) -> UpdateResult {
        let mut update = UpdateResult::empty();
        update.set(
            UpdateResult::LAYOUT,
            self.intersects(Self::MEASURE | Self::LAYOUT),
        );
        update.set(UpdateResult::RENDER, self.contains(Self::RENDER));
        update
    }
}

#[derive(Default)]
pub(super) struct NodeCaches {
    measure: Cache<(Constraints, GeometryEnvironment), (Bounds, EnvMask)>,
    layout: Cache<(Bounds, GeometryEnvironment), EnvMask>,
    render: Cache<(), (Draw, EnvMask)>,
}

impl NodeCaches {
    pub fn cached_measure(
        &self,
        constraints: Constraints,
        env: &GeometryEnvironment,
    ) -> Option<(Bounds, EnvMask)> {
        self.measure
            .get_if(|(stored_constraints, stored_env), (_, reads)| {
                *stored_constraints == constraints && stored_env.matches(env, *reads)
            })
            .copied()
    }

    pub fn store_measure(
        &mut self,
        constraints: Constraints,
        env: GeometryEnvironment,
        bounds: Bounds,
        mut dependencies: EnvMask,
        placed_children: bool,
    ) -> EnvMask {
        if placed_children {
            // Measurement wrote descendant placement. After a metric change the parent can
            // replay layout and measurement in a different order, or omit either call.
            let metrics = EnvMask::DPI | EnvMask::VIEWPORT_SIZE;
            dependencies |= metrics;
            if let Some(layout_dependencies) = self.layout.value_mut() {
                *layout_dependencies |= metrics;
            }
        }
        self.measure
            .store((constraints, env), (bounds, dependencies));
        dependencies
    }

    pub fn cached_layout(&self, bounds: Bounds, env: &GeometryEnvironment) -> Option<EnvMask> {
        self.layout
            .get_if(|(stored_bounds, stored_env), reads| {
                *stored_bounds == bounds && stored_env.matches(env, *reads)
            })
            .copied()
    }

    pub fn store_layout(
        &mut self,
        bounds: Bounds,
        env: GeometryEnvironment,
        dependencies: EnvMask,
    ) {
        self.layout.store((bounds, env), dependencies);
    }

    pub fn has_layout_for(&self, bounds: Bounds) -> bool {
        self.layout
            .key()
            .is_some_and(|(laid_out_bounds, _)| *laid_out_bounds == bounds)
    }

    pub fn cached_or_render(
        &mut self,
        refresh: bool,
        render: impl FnOnce() -> Result<(Draw, EnvMask), RenderError>,
    ) -> Result<&Draw, RenderError> {
        self.render
            .get_or_try_insert_with((), refresh, render)
            .map(|(draw, _)| draw)
    }

    pub fn invalidate(&mut self, flags: UpdateResult) {
        if flags.contains(UpdateResult::LAYOUT) {
            self.measure.invalidate();
            self.layout.invalidate();
        }
        if flags.contains(UpdateResult::RENDER) {
            self.render.invalidate();
        }
    }

    pub fn invalidate_render(&mut self) {
        self.render.invalidate();
    }

    /// Each entry records the environment used to compute that particular result.
    pub fn invalidate_env(&mut self, changed: EnvMask, affected: &mut InvalidatedCaches) {
        if changed.is_empty() {
            return;
        }
        if self
            .measure
            .invalidate_if(|(_, reads)| reads.intersects(changed))
        {
            affected.insert(InvalidatedCaches::MEASURE);
        }
        // A child's current placement can survive a more recent parent layout that did not
        // place it. Reopen the layout path even when that parent observed no dependency.
        if self.layout.invalidate_if(|reads| {
            affected.contains(InvalidatedCaches::LAYOUT) || reads.intersects(changed)
        }) {
            affected.insert(InvalidatedCaches::LAYOUT);
        }
        if self
            .render
            .invalidate_if(|(_, reads)| reads.intersects(changed))
        {
            affected.insert(InvalidatedCaches::RENDER);
        }
    }

    #[cfg(test)]
    pub fn has_measure(&self) -> bool {
        self.measure.value().is_some()
    }

    #[cfg(test)]
    pub fn has_layout(&self) -> bool {
        self.layout.value().is_some()
    }

    #[cfg(test)]
    pub fn has_render(&self) -> bool {
        self.render.get(&()).is_some()
    }

    #[cfg(test)]
    pub fn measure_deps(&self) -> Option<EnvMask> {
        self.measure.value().map(|(_, deps)| *deps)
    }

    #[cfg(test)]
    pub fn layout_deps(&self) -> Option<EnvMask> {
        self.layout.value().copied()
    }

    #[cfg(test)]
    pub fn render_draw(&self) -> Option<&Draw> {
        self.render.get(&()).map(|(draw, _)| draw)
    }

    #[cfg(test)]
    pub fn render_deps(&self) -> Option<EnvMask> {
        self.render.get(&()).map(|(_, deps)| *deps)
    }
}

pub(super) struct UiNode {
    // identity
    label: Option<String>,
    key: UiKey,

    // tree
    parent: Option<NodeId>,
    kind: NodeKind,
    phase: WidgetPhase,
    active_children_changed: bool,

    // Current placement assigned by the parent, independent of layout cache validity.
    placement: Option<Placement>,

    caches: NodeCaches,

    // Taken during recursive callbacks to borrow the child links independently of the arena.
    body: Option<Box<dyn AnyWidget>>,
}

impl UiNode {
    pub fn new(
        label: Option<String>,
        key: UiKey,
        parent: Option<NodeId>,
        kind: NodeKind,
        phase: WidgetPhase,
        body: Box<dyn AnyWidget>,
    ) -> Self {
        Self {
            label,
            key,
            parent,
            kind,
            phase,
            active_children_changed: false,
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

    pub fn is_window(&self) -> bool {
        self.kind == NodeKind::Window
    }

    #[cfg(test)]
    pub fn phase(&self) -> WidgetPhase {
        self.phase
    }

    pub fn is_participating(&self) -> bool {
        self.phase.is_participating()
    }

    pub fn is_active(&self) -> bool {
        self.phase.accepts_input()
    }

    pub fn is_exiting(&self) -> bool {
        self.phase == WidgetPhase::Exiting
    }

    pub fn set_identity(&mut self, label: Option<&str>, key: UiKey) {
        if self.label.as_deref() != label {
            self.label = label.map(str::to_owned);
        }
        self.key = key;
    }

    pub fn revive_if_needed(&mut self, can_poll: bool) {
        // A Window -> ordinary host replacement may preserve its children's identities.
        // Outside a poll driver there is no callback that could finish a pending entry.
        if self.phase == WidgetPhase::Exiting || !can_poll {
            self.phase = WidgetPhase::Active;
        }
    }

    pub fn mark_exiting(&mut self) -> bool {
        if self.phase == WidgetPhase::Exiting {
            return false;
        }
        self.phase = WidgetPhase::Exiting;
        true
    }

    pub fn enter(&mut self) -> bool {
        if self.phase != WidgetPhase::PendingEnter {
            return false;
        }
        self.phase = WidgetPhase::Active;
        true
    }

    pub fn mark_active_children_changed(&mut self) {
        self.active_children_changed = true;
    }

    pub fn take_poll_info(&mut self, membership_changed: bool) -> PollInfo {
        PollInfo {
            phase: self.phase,
            active_children_changed: std::mem::take(&mut self.active_children_changed)
                || membership_changed,
        }
    }

    pub fn placement(&self) -> Option<Placement> {
        self.placement
    }

    pub fn set_placement(&mut self, position: Position) {
        if self
            .placement
            .is_none_or(|old| old.bounds() != position.bounds)
        {
            self.caches.invalidate_render();
        }
        self.placement = Some(Placement::new(position, self.placement));
    }

    pub fn has_current_layout(&self) -> bool {
        self.placement
            .is_some_and(|placement| self.caches.has_layout_for(placement.bounds()))
    }

    pub fn caches(&self) -> &NodeCaches {
        &self.caches
    }

    pub fn caches_mut(&mut self) -> &mut NodeCaches {
        &mut self.caches
    }

    pub fn invalidate(&mut self, flags: UpdateResult) {
        self.caches.invalidate(flags);
    }

    pub fn invalidate_env(&mut self, changed: EnvMask, affected: &mut InvalidatedCaches) {
        self.caches.invalidate_env(changed, affected);
    }

    pub fn child_ids(&self) -> impl ExactSizeIterator<Item = NodeId> + DoubleEndedIterator {
        self.body().child_ids()
    }

    pub fn child_count(&self) -> usize {
        self.body().child_count()
    }

    pub fn child_id(&self, index: usize) -> NodeId {
        self.body().child_id(index)
    }

    pub fn body(&self) -> &dyn AnyWidget {
        self.body.as_deref().expect("live node has a mounted body")
    }

    pub fn body_mut(&mut self) -> &mut dyn AnyWidget {
        self.body
            .as_deref_mut()
            .expect("live node has a mounted body")
    }

    pub fn take_body(&mut self) -> Box<dyn AnyWidget> {
        self.body
            .take()
            .expect("body must be restored after callbacks")
    }

    pub fn restore_body(&mut self, body: Box<dyn AnyWidget>) {
        debug_assert!(self.body.is_none());
        self.body = Some(body);
    }

    pub fn cached_or_render(
        &mut self,
        bounds: Bounds,
        refresh: bool,
        render: impl FnOnce(&dyn AnyWidget, Bounds) -> Result<(Draw, EnvMask), RenderError>,
    ) -> Result<&Draw, RenderError> {
        let body = self.body.as_deref().expect("live node has a mounted body");
        self.caches
            .cached_or_render(refresh, || render(body, bounds))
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
