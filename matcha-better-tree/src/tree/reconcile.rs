//! View-to-widget reconciliation, sibling matching, and child lifecycle transitions.

pub(crate) mod host;

use std::collections::HashMap;

use super::Tree;
use super::mount::{AnyView, AnyWidget};
use super::node::{UiKey, UiNode};
use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::FrameEnv;
use crate::services::Services;
use crate::widget::{ChildLink, DynView, UpdateResult, View, WidgetPhase};
use crate::window::config::WindowSpec;
use host::{ReconcileCtx, ReconcileHost, StandaloneHost};

// Matching contract (optimisation contract: violating it never corrupts the tree, it only makes
// state follow the wrong view):
// - Explicit keys must be unique among siblings. Checked by a `debug_assert!` in
//   `DeclContext::child_with`; in release the first remaining old child with that key wins.
// - Unkeyed siblings of the same type are matched by order of appearance. Reordering them moves
//   their state with the position, not with the view; give them explicit keys to reorder.

enum DeclarationMode {
    Build(WidgetPhase),
    Update,
}

/// Context-free reconciliation data, retained after the observed callback returns.
pub(super) struct Declaration<'a, P> {
    current: NodeId,
    old_children: Vec<Candidate>,
    queued: Vec<QueuedView<'a, P>>,
    mode: DeclarationMode,
    can_poll: bool,
    window: Option<WindowSpec<'a>>,
}

pub(crate) struct Candidate {
    key: UiKey,
    node: NodeId,
    index: usize,
    exiting: bool,
}

struct Reconciled {
    node: NodeId,
    layout_changed: bool,
    replaced: bool,
}

struct QueuedView<'a, P> {
    key: UiKey,
    existing: Option<Candidate>,
    view: &'a dyn AnyView,
    data: P,
    z_index: i32,
}

impl<'a, P> Declaration<'a, P> {
    pub fn for_build(current: NodeId, old_children: Vec<Candidate>, can_poll: bool) -> Self {
        Self {
            current,
            old_children,
            queued: Vec::new(),
            mode: DeclarationMode::Build(WidgetPhase::Active),
            can_poll,
            window: None,
        }
    }

    pub fn for_update(current: NodeId, old_children: Vec<Candidate>, can_poll: bool) -> Self {
        Self {
            current,
            old_children,
            queued: Vec::new(),
            mode: DeclarationMode::Update,
            can_poll,
            window: None,
        }
    }

    pub fn build_phase(&self) -> WidgetPhase {
        match self.mode {
            DeclarationMode::Build(phase) => phase,
            DeclarationMode::Update => unreachable!("build_phase called on update declaration"),
        }
    }

    fn is_update(&self) -> bool {
        matches!(self.mode, DeclarationMode::Update)
    }

    pub fn is_window(&self) -> bool {
        self.window.is_some()
    }

    pub fn context<'env>(
        &'env mut self,
        context: &'env mut Context<'_>,
    ) -> DeclContext<'a, 'env, P> {
        DeclContext {
            declaration: self,
            context: context.reborrow(),
        }
    }

    /// Reconcile declared children and retiring links. Only participating children affect
    /// the parent's layout, even though every retained child receives its declaration updates.
    pub fn finish(
        mut self,
        tree: &mut Tree,
        rec: &mut ReconcileCtx<'_>,
        links: &mut Vec<ChildLink<P>>,
    ) -> bool
    where
        P: PartialEq,
    {
        if let Some(spec) = self.window {
            if let Some(mut scope) = rec.enter_window(self.current, spec) {
                return self.reconcile_children(tree, &mut scope.context(), links, false);
            }
            for queued in self.queued.drain(..) {
                if let Some(old) = queued.existing {
                    self.old_children.push(old);
                }
            }
            return self.reconcile_children(tree, rec, links, false);
        }
        // Only a surviving parent's ordinary child links can be kept until poll.
        // A replaced parent loses its typed links.
        let can_exit = self.is_update() && rec.can_poll();
        self.reconcile_children(tree, rec, links, can_exit)
    }

    fn reconcile_children(
        self,
        tree: &mut Tree,
        rec: &mut ReconcileCtx<'_>,
        links: &mut Vec<ChildLink<P>>,
        can_exit: bool,
    ) -> bool
    where
        P: PartialEq,
    {
        let previous_active: Vec<_> = tree.participating_ids(links).collect();
        let mut retained_exits = false;
        let mut layout_changed = false;
        for old in self.old_children {
            let node = tree.node_ref_mut(old.node).expect("live omitted child");
            if !can_exit || node.is_window() || !node.is_participating() {
                tree.remove_subtree(old.node, &mut |id| rec.host().remove_window(id));
                continue;
            }
            retained_exits = true;
            if node.mark_exiting() {
                layout_changed |= tree.remove_nested_windows(old.node, rec.host());
            }
        }

        let mut declared = Vec::with_capacity(self.queued.len());
        let mut active_changed = false;
        let mut replacements = Vec::new();
        for child in self.queued {
            let node = match child.existing {
                Some(old) => {
                    let change = tree.update_node(old.node, child.view, rec);
                    if change.node != old.node {
                        replacements.push((old.node, change.node));
                    }
                    if tree.participates(change.node) {
                        layout_changed |= change.layout_changed
                            || links
                                .get(old.index)
                                .is_some_and(|link| link.data != child.data);
                        active_changed |= change.replaced;
                    }
                    change.node
                }
                None => tree.build_new(Some(self.current), child.view, rec),
            };
            declared.push(ChildLink {
                node,
                data: child.data,
                z_index: child.z_index,
            });
        }
        if retained_exits {
            Self::merge_exiting(tree, links, declared, &replacements);
        } else {
            *links = declared;
        }
        active_changed |= tree.participating_ids(links).ne(previous_active);
        if active_changed && matches!(self.mode, DeclarationMode::Update) {
            tree.node_ref_mut(self.current)
                .expect("mounted parent")
                .mark_active_children_changed();
        }
        active_changed || layout_changed
    }

    // Anchor each run of retirees before its nearest surviving old successor, or at the
    // end if none remains. Declared siblings always follow their new declaration order.
    fn merge_exiting(
        tree: &Tree,
        links: &mut Vec<ChildLink<P>>,
        declared: Vec<ChildLink<P>>,
        replacements: &[(NodeId, NodeId)],
    ) {
        let mut before = HashMap::new();
        let mut run = Vec::new();
        for old in links.drain(..) {
            let resolved = replacements
                .iter()
                .find_map(|&(old_id, new_id)| (old_id == old.node).then_some(new_id))
                .unwrap_or(old.node);
            if let Some(node) = tree.node_ref(resolved) {
                if node.is_exiting() {
                    run.push(old);
                } else if !run.is_empty() {
                    before.insert(resolved, std::mem::take(&mut run));
                }
            }
        }
        for child in declared {
            if let Some(mut retirees) = before.remove(&child.node) {
                links.append(&mut retirees);
            }
            links.push(child);
        }
        links.append(&mut run);
    }
}

/// Declared views live for `'a`, independently of the callback's service borrow (`'env`).
/// Only declaration data survives the callback; its observed Context cannot escape.
pub struct DeclContext<'a, 'env, P = ()> {
    declaration: &'env mut Declaration<'a, P>,
    context: Context<'env>,
}

impl<'a, 'env, P> DeclContext<'a, 'env, P> {
    pub fn context(&mut self) -> &mut Context<'env> {
        &mut self.context
    }

    /// Build this widget in `PendingEnter`: it can poll but takes no part in layout, drawing,
    /// or input until it returns [`Lifecycle::Enter`](crate::widget::Lifecycle::Enter).
    /// Has no effect in `Widget::update`.
    pub fn start_inactive(&mut self) {
        if self.declaration.can_poll
            && let DeclarationMode::Build(phase) = &mut self.declaration.mode
        {
            *phase = WidgetPhase::PendingEnter;
        }
    }

    /// Declare a child and the properties this parent uses for its measurement and layout.
    /// A change to the ordered child links invalidates this parent's measure and layout caches.
    pub fn child_with<V: View>(&mut self, view: &'a V, data: P) {
        self.child_with_z_index(view, data, 0);
    }

    /// Declare a child and its stacking order among siblings. Higher values paint in
    /// front and are hit-tested first. Equal values follow declaration order, and a
    /// child's whole subtree stays above its parent's own drawing even at negative values.
    /// Changing only the z-index preserves layout, polling order, and widget identity.
    /// A retiring child keeps its last declared z-index until removal or revival.
    pub fn child_with_z_index<V: View>(&mut self, view: &'a V, data: P, z_index: i32) {
        self.push_child(view, data, z_index);
    }

    /// Declare a type-erased child [`DynView`] and parent child data.
    pub fn child_dyn_with(&mut self, view: &'a DynView, data: P) {
        self.child_dyn_with_z_index(view, data, 0);
    }

    /// Declare a type-erased child [`DynView`], parent child data, and stacking order.
    pub fn child_dyn_with_z_index(&mut self, view: &'a DynView, data: P, z_index: i32) {
        self.push_child(view.as_any_view(), data, z_index);
    }

    fn push_child(&mut self, view: &'a dyn AnyView, data: P, z_index: i32) {
        let key = view.ui_key();
        let declaration = &mut *self.declaration;
        debug_assert!(
            matches!(key, UiKey::Type(_)) || declaration.queued.iter().all(|q| q.key != key),
            "explicit key {key:?} is used by more than one sibling"
        );
        let existing = declaration
            .old_children
            .iter()
            .rposition(|old| old.key == key && (!old.exiting || matches!(key, UiKey::Key(_))))
            .map(|index| declaration.old_children.remove(index));
        declaration.queued.push(QueuedView {
            key,
            existing,
            view,
            data,
            z_index,
        });
    }
}

impl<'a> DeclContext<'a, '_> {
    /// Declare a child of a parent whose child properties are unit.
    pub fn child<V: View>(&mut self, view: &'a V) {
        self.child_with(view, ());
    }

    /// Declare a type-erased child [`DynView`] of a parent whose child properties are unit.
    pub fn child_dyn(&mut self, view: &'a DynView) {
        self.child_dyn_with(view, ());
    }

    pub(crate) fn declare_window<V: View>(&mut self, spec: WindowSpec<'a>, content: &'a V) {
        self.declaration.window = Some(spec);
        self.child(content);
    }
}

impl Tree {
    /// Reconcile a standalone UI tree against `view`.
    /// Standalone trees cannot open native windows; use [`crate::app::App`] for windowed apps.
    /// Call [`crate::pass::poll::poll`] before the next layout, render, or input pass to resolve widget entry and exit.
    pub fn update<V: View>(&mut self, view: &V, env: FrameEnv, services: &mut Services) {
        let mut host = StandaloneHost { services };
        self.reconcile_with(view, env, true, &mut host);
    }

    pub(crate) fn reconcile_with<V: View>(
        &mut self,
        view: &V,
        env: FrameEnv,
        can_poll: bool,
        host: &mut dyn ReconcileHost,
    ) {
        let mut rec = ReconcileCtx::new(host, env, can_poll);
        if let Some(id) = self.root {
            let change = self.update_node(id, view, &mut rec);
            self.root = Some(change.node);
        } else {
            self.nodes.clear();
            self.root = Some(self.build_new(None, view, &mut rec));
        }
    }

    fn build_node(
        &mut self,
        parent: Option<NodeId>,
        id: NodeId,
        view: &dyn AnyView,
        old_children: Vec<Candidate>,
        rec: &mut ReconcileCtx<'_>,
    ) -> UiNode {
        let built = view.build_body(self, id, old_children, rec);
        UiNode::new(
            view.label().map(str::to_owned),
            view.ui_key(),
            parent,
            built.kind,
            built.phase,
            built.body,
        )
    }

    fn build_new(
        &mut self,
        parent: Option<NodeId>,
        view: &dyn AnyView,
        rec: &mut ReconcileCtx<'_>,
    ) -> NodeId {
        let id = self.nodes.reserve();
        // Explicit two-phase allocation: the parent ID exists while children are built,
        // but a reserved node is not yet observable through get/get_mut.
        let node = self.build_node(parent, id, view, Vec::new(), rec);
        self.nodes
            .insert_reserved(id, node)
            .unwrap_or_else(|_| panic!("new node must fill its current reservation"));
        id
    }

    pub(super) fn child_candidates(&self, widget: &dyn AnyWidget) -> Vec<Candidate> {
        // Matching normally consumes siblings in declaration order. Keep the next
        // candidate at the end so claiming an unchanged child takes constant time.
        widget
            .child_ids()
            .enumerate()
            .rev()
            .map(|(index, id)| {
                let node = self.node_ref(id).expect("live child");
                Candidate {
                    node: id,
                    key: node.key(),
                    index,
                    exiting: node.is_exiting(),
                }
            })
            .collect()
    }

    // Return whether this subtree changed so callers invalidate ancestors on the way back up.
    fn update_node(
        &mut self,
        id: NodeId,
        view: &dyn AnyView,
        rec: &mut ReconcileCtx<'_>,
    ) -> Reconciled {
        let node = self.node_ref_mut(id).expect("live update node");
        let was_exiting = node.is_exiting();
        let was_window = node.is_window();
        let mut body = node.take_body();
        if let Some(result) = body.try_update(view, self, id, rec) {
            let node = self.node_ref_mut(id).expect("live update node");
            node.revive_if_needed(rec.can_poll());
            node.set_identity(view.label(), view.ui_key());
            node.restore_body(body);
            node.invalidate(result);
            // A native window's content cannot affect its parent's size.
            Reconciled {
                node: id,
                layout_changed: result.contains(UpdateResult::LAYOUT) && !was_window,
                replaced: false,
            }
        } else {
            if was_window {
                rec.host().remove_window(id);
            }
            // A replacement takes over child identities and declares its own typed properties.
            let mut old_children = self.child_candidates(body.as_ref());
            // The new parent cannot own the old parent's typed links for retiring children.
            // A replaced retiree itself is never revived by reusing one of its descendants.
            old_children.retain(|child| {
                if was_exiting || child.exiting {
                    self.remove_subtree(child.node, &mut |id| rec.host().remove_window(id));
                    false
                } else {
                    true
                }
            });
            drop(body);
            // Release the old slot and reserve it immediately so the replacement reuses
            // the same slot with generation + 1, invalidating stale external NodeIds.
            let parent = self
                .nodes
                .remove(id)
                .expect("live replacement node")
                .parent();
            let new_id = self.nodes.reserve();
            for child in &old_children {
                self.node_ref_mut(child.node)
                    .expect("live surviving child")
                    .set_parent(Some(new_id));
            }
            let node = self.build_node(parent, new_id, view, old_children, rec);
            let environment_changed = was_window || node.is_window();
            self.nodes
                .insert_reserved(new_id, node)
                .unwrap_or_else(|_| panic!("replacement node must fill its current reservation"));
            if environment_changed {
                self.invalidate_caches_from(new_id, UpdateResult::LAYOUT | UpdateResult::RENDER);
            }
            Reconciled {
                node: new_id,
                layout_changed: true,
                replaced: true,
            }
        }
    }

    // A native window has its own input, polling, and drawing lifetime. Close it when
    // its declaration disappears, even if an ordinary ancestor stays for its exit.
    fn remove_nested_windows(&mut self, id: NodeId, host: &mut dyn ReconcileHost) -> bool {
        let mut child_removed = false;
        let mut layout_changed = false;
        self.with_body_mut(id, |tree, body| {
            body.retain_children(&mut |child| {
                if tree.node_ref(child).expect("live child").is_window() {
                    tree.remove_subtree(child, &mut |id| host.remove_window(id));
                    child_removed = true;
                    false
                } else {
                    layout_changed |= tree.remove_nested_windows(child, host);
                    true
                }
            });
        });
        let node = self.node_ref_mut(id).expect("live retiree");
        if child_removed {
            node.mark_active_children_changed();
        }
        if child_removed || layout_changed {
            node.invalidate(UpdateResult::LAYOUT);
            return node.is_participating();
        }
        false
    }
}
