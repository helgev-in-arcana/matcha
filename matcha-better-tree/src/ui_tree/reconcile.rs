//! View-to-widget reconciliation, sibling matching, and child lifecycle transitions.

use std::collections::HashMap;

use web_time::Instant;

use super::context::Context;
use super::env::FrameEnv;
use super::mount::{AnyView, ChildLink};
use super::node::UiKey;
use super::widget::{UpdateResult, View, WidgetPhase};
use super::{NodeId, Services, UiTree};
use crate::services::{PlatformState, SharedServices};
use crate::window::config::WindowSpec;

/// Host hooks supplied during reconciliation to handle window scopes and services.
pub(crate) trait ReconcileHost {
    fn context_parts(&mut self) -> (&mut PlatformState, &mut SharedServices);

    /// Enter a window declaration's scope, returning its child environment when live.
    /// When returning `None`, `leave_window` will not be called for this node.
    fn enter_window(
        &mut self,
        node: NodeId,
        spec: WindowSpec<'_>,
        frame_time: Instant,
    ) -> Option<FrameEnv>;

    fn leave_window(&mut self);

    fn remove_window(&mut self, node: NodeId);
}

pub(super) struct ReconcileCtx<'a> {
    host: &'a mut dyn ReconcileHost,
    env: FrameEnv,
    can_poll: bool,
}

impl<'a> ReconcileCtx<'a> {
    pub fn new(host: &'a mut dyn ReconcileHost, env: FrameEnv, can_poll: bool) -> Self {
        Self {
            host,
            env,
            can_poll,
        }
    }

    pub fn host(&mut self) -> &mut dyn ReconcileHost {
        self.host
    }

    pub fn env(&self) -> FrameEnv {
        self.env
    }

    pub fn can_poll(&self) -> bool {
        self.can_poll
    }
}

struct WindowScopeGuard<'a> {
    host: &'a mut dyn ReconcileHost,
}

impl Drop for WindowScopeGuard<'_> {
    fn drop(&mut self) {
        self.host.leave_window();
    }
}

struct StandaloneHost<'a> {
    services: &'a mut Services,
}

impl ReconcileHost for StandaloneHost<'_> {
    fn context_parts(&mut self) -> (&mut PlatformState, &mut SharedServices) {
        self.services.parts_mut()
    }

    fn enter_window(&mut self, _: NodeId, _: WindowSpec<'_>, _: Instant) -> Option<FrameEnv> {
        log::error!("Opening declared window: standalone UiTree requires an App host");
        None
    }

    fn leave_window(&mut self) {}

    fn remove_window(&mut self, _: NodeId) {}
}

// Matching contract (optimisation contract: violating it never corrupts the tree, it only makes
// state follow the wrong view):
// - Explicit keys must be unique among siblings. Checked by a `debug_assert!` in
//   `DeclContext::child_with`; in release the first remaining old child with that key wins.
// - Unkeyed siblings of the same type are matched by order of appearance. Reordering them moves
//   their state with the position, not with the view; give them explicit keys to reorder.

/// Declared views live for `'a`, independently of the callback's service borrow (`'env`).
/// Only declaration data survives the callback; its observed Context cannot escape.
pub struct DeclContext<'a, 'env, P = ()> {
    declaration: &'env mut Declaration<'a, P>,
    context: Context<'env>,
}

/// Context-free reconciliation data, retained after the observed callback returns.
pub(super) struct Declaration<'a, P> {
    current: NodeId,
    old_children: Vec<Candidate>,
    queued: Vec<QueuedView<'a, P>>,
    // Only build may choose how its node first participates.
    initial_phase: Option<WidgetPhase>,
    can_poll: bool,
    window: Option<WindowSpec<'a>>,
}

pub(super) struct Candidate {
    pub key: UiKey,
    pub node: NodeId,
    pub index: usize,
    pub exiting: bool,
}

struct Reconciled {
    layout_changed: bool,
    replaced: bool,
}

struct QueuedView<'a, P> {
    key: UiKey,
    existing: Option<Candidate>,
    view: &'a dyn AnyView,
    data: P,
}

impl<'a, P> Declaration<'a, P> {
    pub fn new(
        current: NodeId,
        old_children: Vec<Candidate>,
        initial_phase: Option<WidgetPhase>,
        can_poll: bool,
    ) -> Self {
        Self {
            current,
            old_children,
            queued: Vec::new(),
            initial_phase,
            can_poll,
            window: None,
        }
    }

    pub fn initial_phase(&self) -> Option<WidgetPhase> {
        self.initial_phase
    }

    pub fn is_window(&self) -> bool {
        self.window.is_some()
    }

    pub fn context<'env>(
        &'env mut self,
        context: &'env mut Context<'env>,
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
        tree: &mut UiTree,
        rec: &mut ReconcileCtx<'_>,
        links: &mut Vec<ChildLink<P>>,
    ) -> bool
    where
        P: PartialEq,
    {
        if let Some(spec) = self.window {
            if let Some(window_env) = rec
                .host
                .enter_window(self.current, spec, rec.env.frame_time)
            {
                let guard = WindowScopeGuard { host: rec.host };
                let mut child_rec = ReconcileCtx {
                    host: guard.host,
                    env: window_env,
                    can_poll: true,
                };
                return self.reconcile_children(tree, &mut child_rec, links, false);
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
        let can_exit = self.initial_phase.is_none() && rec.can_poll;
        self.reconcile_children(tree, rec, links, can_exit)
    }

    fn reconcile_children(
        self,
        tree: &mut UiTree,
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
                tree.remove_reverse_scan_order(old.node, &mut |id| rec.host.remove_window(id));
                continue;
            }
            retained_exits = true;
            if node.mark_exiting() {
                layout_changed |= tree.remove_nested_windows(old.node, rec.host);
            }
        }

        let mut declared = Vec::with_capacity(self.queued.len());
        let mut active_changed = false;
        for child in self.queued {
            let node = match child.existing {
                Some(old) => {
                    let change = tree.update_node(old.node, child.view, rec);
                    if tree.participates(old.node) {
                        layout_changed |= change.layout_changed
                            || links
                                .get(old.index)
                                .is_some_and(|link| link.data != child.data);
                        active_changed |= change.replaced;
                    }
                    old.node
                }
                None => tree.build_new(Some(self.current), child.view, rec),
            };
            declared.push(ChildLink {
                node,
                data: child.data,
            });
        }
        if retained_exits {
            Self::merge_exiting(tree, links, declared);
        } else {
            *links = declared;
        }
        active_changed |= tree.participating_ids(links).ne(previous_active);
        if active_changed && self.initial_phase.is_none() {
            tree.node_ref_mut(self.current)
                .expect("mounted parent")
                .mark_active_children_changed();
        }
        active_changed || layout_changed
    }

    // Anchor each run of retirees before its nearest surviving old successor, or at the
    // end if none remains. Declared siblings always follow their new declaration order.
    fn merge_exiting(tree: &UiTree, links: &mut Vec<ChildLink<P>>, declared: Vec<ChildLink<P>>) {
        let mut before = HashMap::new();
        let mut run = Vec::new();
        for old in links.drain(..) {
            if let Some(node) = tree.node_ref(old.node) {
                if node.is_exiting() {
                    run.push(old);
                } else if !run.is_empty() {
                    before.insert(old.node, std::mem::take(&mut run));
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

impl<'a, 'env, P> DeclContext<'a, 'env, P> {
    pub fn context(&mut self) -> &mut Context<'env> {
        &mut self.context
    }

    /// Build this widget in `PendingEnter`: it can poll but takes no part in layout, drawing,
    /// or input until it returns [`Lifecycle::Enter`](super::widget::Lifecycle::Enter).
    /// Has no effect in `Widget::update`.
    pub fn start_inactive(&mut self) {
        if self.declaration.can_poll
            && let Some(phase) = &mut self.declaration.initial_phase
        {
            *phase = WidgetPhase::PendingEnter;
        }
    }

    /// Declare a child and the properties this parent uses for its measurement and layout.
    /// A change to the ordered child links invalidates this parent's measure and layout caches.
    pub fn child_with<V: View>(&mut self, view: &'a V, data: P) {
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
        });
    }
}

impl<'a> DeclContext<'a, '_> {
    /// Declare a child of a parent whose child properties are unit.
    pub fn child<V: View>(&mut self, view: &'a V) {
        self.child_with(view, ());
    }

    pub(crate) fn declare_window<V: View>(&mut self, spec: WindowSpec<'a>, content: &'a V) {
        self.declaration.window = Some(spec);
        self.child(content);
    }
}

impl UiTree {
    /// Reconcile a standalone UI tree against `view`.
    /// Standalone trees cannot open native windows; use [`crate::App`] for windowed apps.
    /// Call [`Self::poll`] before the next layout, render, or input pass to resolve widget entry and exit.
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
            self.update_node(id, view, &mut rec);
        } else {
            self.nodes.clear();
            self.root = Some(self.build_new(None, view, &mut rec));
        }
    }

    /// Remove all nodes from the tree.
    pub fn clear(&mut self) {
        if let Some(root) = self.root.take() {
            self.remove_reverse_scan_order(root, &mut |_| {});
        }
        self.nodes.clear();
    }

    pub(crate) fn clear_with(&mut self, host: &mut dyn ReconcileHost) {
        if let Some(root) = self.root.take() {
            self.remove_reverse_scan_order(root, &mut |id| host.remove_window(id));
        }
        self.nodes.clear();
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
        let node = view.build_node(self, parent, id, Vec::new(), rec);
        self.nodes
            .insert_reserved(id, node)
            .unwrap_or_else(|_| panic!("new node must fill its current reservation"));
        id
    }

    pub(super) fn child_candidates(&self, widget: &dyn super::mount::AnyWidget) -> Vec<Candidate> {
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
                layout_changed: result.contains(UpdateResult::LAYOUT) && !was_window,
                replaced: false,
            }
        } else {
            if was_window {
                rec.host.remove_window(id);
            }
            // A replacement takes over child identities and declares its own typed properties.
            let mut old_children = self.child_candidates(body.as_ref());
            // The new parent cannot own the old parent's typed links for retiring children.
            // A replaced retiree itself is never revived by reusing one of its descendants.
            old_children.retain(|child| {
                if was_exiting || child.exiting {
                    self.remove_reverse_scan_order(child.node, &mut |id| {
                        rec.host.remove_window(id)
                    });
                    false
                } else {
                    true
                }
            });
            drop(body);
            let parent = self.node_ref(id).expect("live replacement node").parent();
            let node = view.build_node(self, parent, id, old_children, rec);
            let environment_changed = was_window || node.is_window();
            *self.node_ref_mut(id).expect("live replacement node") = node;
            if environment_changed {
                self.invalidate_caches_from(id, UpdateResult::LAYOUT | UpdateResult::RENDER);
            }
            Reconciled {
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
                    tree.remove_reverse_scan_order(child, &mut |id| host.remove_window(id));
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

    pub(super) fn remove_reverse_scan_order(
        &mut self,
        id: NodeId,
        on_remove_window: &mut impl FnMut(NodeId),
    ) {
        let Some(node) = self.nodes.remove(id) else {
            return;
        };
        for child in node.child_ids().rev() {
            self.remove_reverse_scan_order(child, on_remove_window);
        }
        if node.is_window() {
            on_remove_window(id);
        }
    }
}
