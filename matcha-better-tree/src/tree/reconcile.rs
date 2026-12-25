//! View-to-widget reconciliation, sibling matching, and child lifecycle transitions.

pub(crate) mod host;

use std::collections::HashMap;

use super::Tree;
use super::mount::{AnyView, AnyWidget, ChildLink, Mount};
use super::node::{NodeKind, UiKey, UiNode};
use crate::arena::Id as NodeId;
use crate::env::FrameEnv;
use crate::layer::DetachedLayer;
use crate::provide::ProvidedValue;
use crate::widget::{Dirty, View};
use crate::window::config::WindowSpec;
use host::{ReconcileCtx, ReconcileHost};

// Matching contract (optimisation contract: violating it never corrupts the tree, it only makes
// state follow the wrong view):
// - Explicit keys must be unique among siblings. Checked by a `debug_assert!` in
//   `DeclContext::child_with`; in release the first remaining old child with that key wins.
// - Unkeyed siblings of the same type are matched by order of appearance. Reordering them moves
//   their state with the position, not with the view; give them explicit keys to reorder.

enum DeclKind<'a> {
    Widget,
    Window(&'a WindowSpec),
    Layer(DetachedLayer),
    Provided(ProvidedValue),
}

/// Direct children declared by a parent in [`Widget::children`](crate::widget::Widget::children).
/// Borrowed views must live through reconciliation. Owned views are boxed for the
/// duration of the declaration and dropped after use. Both use the same sibling
/// matching rules, parent data and stacking order.
pub struct DeclContext<'a, P = ()> {
    current: NodeId,
    old_children: Vec<Candidate>,
    queued: Vec<QueuedView<'a, P>>,
    kind: DeclKind<'a>,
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
}

enum DeclaredView<'a> {
    Borrowed(&'a dyn AnyView),
    Owned(Box<dyn AnyView>),
}

impl DeclaredView<'_> {
    fn as_view(&self) -> &dyn AnyView {
        match self {
            Self::Borrowed(view) => *view,
            Self::Owned(view) => view.as_ref(),
        }
    }
}

struct QueuedView<'a, P> {
    key: UiKey,
    existing: Option<Candidate>,
    view: DeclaredView<'a>,
    data: P,
    z_index: i32,
}

impl<'a, P: PartialEq> DeclContext<'a, P> {
    pub(super) fn new(current: NodeId, old_children: Vec<Candidate>) -> Self {
        Self {
            current,
            old_children,
            queued: Vec::new(),
            kind: DeclKind::Widget,
        }
    }

    pub(super) fn node_kind(&self) -> NodeKind {
        match self.kind {
            DeclKind::Widget | DeclKind::Provided(_) => NodeKind::Widget,
            DeclKind::Window(_) => NodeKind::Window,
            DeclKind::Layer(layer) => NodeKind::Layer(layer),
        }
    }

    pub(super) fn take_provided(&mut self) -> Option<ProvidedValue> {
        match std::mem::replace(&mut self.kind, DeclKind::Widget) {
            DeclKind::Provided(provided) => Some(provided),
            other => {
                self.kind = other;
                None
            }
        }
    }

    pub(super) fn build_children(
        self,
        tree: &mut Tree,
        rec: &mut ReconcileCtx<'_>,
    ) -> Vec<ChildLink<P>> {
        let mut links = Vec::new();
        self.finish(tree, rec, &mut links);
        links
    }

    pub(super) fn update_children(
        self,
        tree: &mut Tree,
        rec: &mut ReconcileCtx<'_>,
        links: &mut Vec<ChildLink<P>>,
    ) -> bool {
        let parent = self.current;
        let previous_active: Vec<_> = tree.parent_layout_ids(links).collect();
        let layout_changed = self.finish(tree, rec, links);
        let membership_changed = tree.parent_layout_ids(links).ne(previous_active);
        if membership_changed {
            tree.node_ref_mut(parent)
                .expect("mounted parent")
                .mark_active_children_changed();
        }
        layout_changed || membership_changed
    }

    /// Only participating children affect the parent's layout, even though every retained
    /// child receives its declaration updates.
    fn finish(
        self,
        tree: &mut Tree,
        rec: &mut ReconcileCtx<'_>,
        links: &mut Vec<ChildLink<P>>,
    ) -> bool {
        if let DeclKind::Window(spec) = self.kind {
            if let Some(mut scope) = rec.enter_window(self.current, spec) {
                return self.reconcile_children(tree, &mut scope.context(), links, false);
            }
            let matched = self.queued.into_iter().filter_map(|child| child.existing);
            for old in self.old_children.into_iter().chain(matched) {
                tree.remove_subtree(old.node, &mut |id| rec.host().remove_window(id));
            }
            links.clear();
            return false;
        }
        // Retirees need their old parent properties. A newly built or replaced parent
        // has no links of its own, even when it inherits matching candidates.
        let can_exit = !links.is_empty() && rec.can_poll();
        self.reconcile_children(tree, rec, links, can_exit)
    }

    fn reconcile_children(
        self,
        tree: &mut Tree,
        rec: &mut ReconcileCtx<'_>,
        links: &mut Vec<ChildLink<P>>,
        can_exit: bool,
    ) -> bool {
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
        for child in self.queued {
            let view = child.view.as_view();
            let node = match child.existing {
                Some(old) => {
                    let change = tree.update_node(old.node, view, rec);
                    // A surviving parent's old link anchors retirees even if its target was
                    // replaced. A newly built parent inherits candidates but has no old links.
                    if let Some(link) = links.get_mut(old.index) {
                        link.node = change.node;
                        if tree.participates_in_parent_layout(change.node) {
                            layout_changed |= change.layout_changed || link.data != child.data;
                        }
                    }
                    change.node
                }
                None => tree.mount_node(Some(self.current), view, Vec::new(), rec),
            };
            declared.push(ChildLink {
                node,
                data: child.data,
                z_index: child.z_index,
            });
        }
        if retained_exits {
            Self::merge_exiting(tree, links, declared);
        } else {
            *links = declared;
        }
        layout_changed
    }

    // Anchor each run of retirees before its nearest surviving old successor, or at the
    // end if none remains. Declared siblings always follow their new declaration order.
    fn merge_exiting(tree: &Tree, links: &mut Vec<ChildLink<P>>, declared: Vec<ChildLink<P>>) {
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

impl<'a, P> DeclContext<'a, P> {
    /// Declare a child and the properties this parent uses for its measurement and layout.
    /// A change to the ordered child links invalidates this parent's measure and layout caches.
    pub fn child_with(&mut self, view: &'a dyn AnyView, data: P) {
        self.child_with_z_index(view, data, 0);
    }

    /// Declare a newly constructed child with parent-specific properties.
    pub fn child_owned_with(&mut self, view: impl View, data: P) {
        self.child_owned_with_z_index(view, data, 0);
    }

    /// Declare a child and its stacking order among siblings. Higher values paint in
    /// front and are hit-tested first. Equal values follow declaration order, and a
    /// child's whole subtree stays above its parent's own drawing even at negative values.
    /// Changing only the z-index preserves layout, polling order, and widget identity.
    /// A retiring child keeps its last declared z-index until removal or revival.
    pub fn child_with_z_index(&mut self, view: &'a dyn AnyView, data: P, z_index: i32) {
        self.push_child(DeclaredView::Borrowed(view), data, z_index);
    }

    /// Like [`Self::child_with_z_index`], taking ownership of the child view.
    pub fn child_owned_with_z_index(&mut self, view: impl View, data: P, z_index: i32) {
        self.push_child(DeclaredView::Owned(Box::new(view)), data, z_index);
    }

    fn push_child(&mut self, view: DeclaredView<'a>, data: P, z_index: i32) {
        let key = view.as_view().ui_key();
        debug_assert!(
            matches!(key, UiKey::Type(_)) || self.queued.iter().all(|q| q.key != key),
            "explicit key {key:?} is used by more than one sibling"
        );
        let existing = self
            .old_children
            .iter()
            .rposition(|old| old.key == key && (!old.exiting || matches!(key, UiKey::Key(_))))
            .map(|index| self.old_children.remove(index));
        self.queued.push(QueuedView {
            key,
            existing,
            view,
            data,
            z_index,
        });
    }
}

impl<'a> DeclContext<'a> {
    /// Declare a child of a parent whose child properties are unit.
    ///
    /// The same unkeyed view may be borrowed multiple times. Each occurrence
    /// mounts its own widget and matches by type and occurrence on update.
    /// Explicit keys must be unique among siblings.
    pub fn child(&mut self, view: &'a dyn AnyView) {
        self.child_with(view, ());
    }

    /// Declare a newly constructed child without storing it in the parent.
    pub fn child_owned(&mut self, view: impl View) {
        self.child_owned_with(view, ());
    }

    pub(crate) fn declare_window<V: View>(&mut self, spec: &'a WindowSpec, content: &'a V) {
        self.kind = DeclKind::Window(spec);
        self.child(content);
    }

    pub(crate) fn declare_layer(&mut self, layer: DetachedLayer, content: &'a dyn AnyView) {
        self.kind = DeclKind::Layer(layer);
        self.child(content);
    }

    pub(crate) fn declare_provided<V: View>(&mut self, value: ProvidedValue, child: &'a V) {
        self.kind = DeclKind::Provided(value);
        self.child(child);
    }
}

impl Tree {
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
            self.root = Some(self.mount_node(None, view, Vec::new(), &mut rec));
        }
    }

    fn mount_node(
        &mut self,
        parent: Option<NodeId>,
        view: &dyn AnyView,
        old_children: Vec<Candidate>,
        rec: &mut ReconcileCtx<'_>,
    ) -> NodeId {
        // Descendants can use the parent's ID while its body is still being built.
        let id = self.nodes.reserve();
        for child in &old_children {
            self.node_ref_mut(child.node)
                .expect("live surviving child")
                .reparent(id);
        }
        let built = view.build_body(Mount {
            tree: self,
            id,
            old_children,
            rec,
        });
        let node = UiNode::new(
            view.label().map(str::to_owned),
            view.ui_key(),
            parent,
            built.kind,
            built.phase,
            built.body,
        );
        self.nodes
            .insert_reserved(id, node)
            .unwrap_or_else(|_| panic!("mounted node must fill its current reservation"));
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
        let was_detached_layer = node.is_detached_layer();
        let mut body = node.take_body();
        if let Some(result) = body.try_update(view, self, id, rec) {
            let node = self.node_ref_mut(id).expect("live update node");
            node.revive_if_needed(rec.can_poll());
            node.set_identity(view.label(), view.ui_key());
            node.restore_body(body);
            node.caches_mut().invalidate(result.dirty);
            if let Some(ty) = result.changed_provider {
                self.invalidate_inherited_from(id, ty);
            }
            // A native window's or detached layer portal's content cannot affect its logical parent's size.
            Reconciled {
                node: id,
                layout_changed: result.dirty.contains(Dirty::LAYOUT)
                    && !was_window
                    && !was_detached_layer,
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
            let had_old_children = !old_children.is_empty();
            let old_provided = body.provided_value();
            drop(body);
            // Release the old slot and reserve it immediately so the replacement reuses
            // the same slot with generation + 1, invalidating stale external NodeIds.
            let parent = self
                .nodes
                .remove(id)
                .expect("live replacement node")
                .parent();
            let new_id = self.mount_node(parent, view, old_children, rec);
            let new_provided = self.node_ref(new_id).and_then(UiNode::provided_value);
            match (old_provided, new_provided) {
                (Some(old), Some(new)) => {
                    if old.type_id() == new.type_id() {
                        if !old.same_value(&new) {
                            self.invalidate_inherited_from(new_id, new.type_id());
                        }
                    } else {
                        self.invalidate_inherited_from(new_id, old.type_id());
                        self.invalidate_inherited_from(new_id, new.type_id());
                    }
                }
                (Some(old), None) => {
                    self.invalidate_inherited_from(new_id, old.type_id());
                }
                (None, Some(new)) if had_old_children => {
                    self.invalidate_inherited_from(new_id, new.type_id());
                }
                (None, Some(_)) | (None, None) => {}
            }
            let replacement = self.node_ref(new_id).expect("mounted replacement");
            if was_window
                || replacement.is_window()
                || was_detached_layer
                || replacement.is_detached_layer()
            {
                self.invalidate_caches_from(new_id, Dirty::LAYOUT | Dirty::RENDER);
            }
            Reconciled {
                node: new_id,
                layout_changed: true,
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
            node.caches_mut().invalidate(Dirty::LAYOUT);
            return node.is_participating();
        }
        false
    }
}
