//! View-to-widget reconciliation, sibling matching, and child lifecycle transitions.

pub(crate) mod host;

use std::collections::HashMap;
#[cfg(debug_assertions)]
use std::collections::HashSet;

use smallvec::SmallVec;

use super::Tree;
use super::mount::{AnyView, BodyUpdate, ChildChanges, ChildLink, Mount, NodeBody};
use super::node::{UiKey, UiNode};
use crate::arena::Id as NodeId;
use crate::env::FrameEnv;
use crate::provide::ProvidedValue;
use crate::widget::{Dirty, View};

use host::{ReconcileCtx, ReconcileHost};

// Matching contract (optimisation contract: violating it never corrupts the tree, it only makes
// state follow the wrong view):
// - Explicit keys must be unique among siblings. Checked by a `debug_assert!` in
//   `DeclContext::child_with`; in release the first remaining old child with that key wins.
// - Unkeyed siblings of the same type are matched by order of appearance. Reordering them moves
//   their state with the position, not with the view; give them explicit keys to reorder.

/// Direct children declared by a parent in [`TreeContext::children`](crate::widget::TreeContext::children).
/// Borrowed views must live through reconciliation. Owned views are boxed for the
/// duration of the declaration and dropped after use. Both use the same sibling
/// matching rules, parent data and stacking order.
pub struct DeclContext<'a, P = ()> {
    current: NodeId,
    old_children: Vec<Candidate>,
    queued: Vec<QueuedView<'a, P>>,
    #[cfg(debug_assertions)]
    explicit_keys: HashSet<u64>,
    pub(super) provided: Option<ProvidedValue>,
}

#[derive(Clone, Copy)]
pub(crate) struct Candidate {
    key: UiKey,
    pub(super) node: NodeId,
    index: usize,
    exiting: bool,
}

impl Candidate {
    // Only an explicit key can revive an exiting child.
    fn reusable(&self) -> bool {
        !self.exiting || matches!(self.key, UiKey::Key(_))
    }
}

struct Reconciled {
    node: NodeId,
    changes: ChildChanges,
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
            #[cfg(debug_assertions)]
            explicit_keys: HashSet::new(),
            provided: None,
        }
    }

    pub(super) fn build_children(
        self,
        tree: &mut Tree,
        rec: &mut ReconcileCtx<'_>,
    ) -> Vec<ChildLink<P>> {
        let mut links = Vec::new();
        self.reconcile_children(tree, rec, &mut links, &mut BodyUpdate::default());
        links
    }

    pub(super) fn update_children(
        self,
        tree: &mut Tree,
        rec: &mut ReconcileCtx<'_>,
        links: &mut Vec<ChildLink<P>>,
        update: &mut BodyUpdate,
    ) {
        // A newly attached portal need not change the layout membership.
        let before = links.iter().any(|link| {
            tree.node_ref(link.node)
                .is_some_and(UiNode::is_detached_layer)
        });
        let previous_active: Vec<_> = tree.parent_layout_ids(links).collect();
        self.reconcile_children(tree, rec, links, update);
        if !before
            && links.iter().any(|link| {
                tree.node_ref(link.node)
                    .is_some_and(UiNode::is_detached_layer)
            })
        {
            update.dirty |= Dirty::BOUNDS;
        }
        if tree.parent_layout_ids(links).ne(previous_active) {
            update.dirty |= Dirty::LAYOUT;
        }
    }

    fn match_children(&mut self) {
        // Same-order matches cost one probe. Allow a few full scans for local
        // edits, then bound the search and shifting work on wide shuffles.
        const FULL_SCANS: usize = 8;
        const SMALL_LIST: usize = 64;
        let old = &mut self.old_children;
        let mut probes_left = old.len() * FULL_SCANS;
        for index in 0..self.queued.len() {
            if old.is_empty() {
                break;
            }
            if probes_left == 0 && old.len().min(self.queued.len() - index) > SMALL_LIST {
                return Self::match_reordered(old, &mut self.queued[index..]);
            }
            let child = &mut self.queued[index];
            let pos = old
                .iter()
                .rposition(|item| item.key == child.key && item.reusable());
            probes_left = probes_left.saturating_sub(old.len() - pos.unwrap_or(0));
            child.existing = pos.map(|i| old.remove(i));
        }
    }

    // Index only a large out-of-order suffix. Consume both lists in declaration
    // order for repeated types, then restore the retirement order of omissions.
    fn match_reordered(old: &mut Vec<Candidate>, queued: &mut [QueuedView<'_, P>]) {
        let mut targets = HashMap::<UiKey, SmallVec<[_; 1]>>::with_capacity(queued.len());
        for child in queued.iter_mut().rev() {
            targets
                .entry(child.key)
                .or_default()
                .push(&mut child.existing);
        }
        old.reverse();
        old.retain(|item| {
            if item.reusable()
                && let Some(slots) = targets.get_mut(&item.key)
                && let Some(slot) = slots.pop()
            {
                *slot = Some(*item);
                return false;
            }
            true
        });
        old.reverse();
    }

    fn reconcile_children(
        mut self,
        tree: &mut Tree,
        rec: &mut ReconcileCtx<'_>,
        links: &mut Vec<ChildLink<P>>,
        update: &mut BodyUpdate,
    ) {
        self.match_children();
        // Retirees need their old parent properties. A newly built or replaced parent
        // has no links of its own, even when it inherits matching candidates.
        let parent = tree.node_ref(self.current);
        let can_exit =
            !links.is_empty() && rec.allow_transitions() && !parent.is_some_and(UiNode::is_window);
        let reads_child_state = parent.is_some_and(|node| node.caches().reads_child_state);
        let mut retained_exits = false;
        for old in self.old_children {
            let node = tree.node_ref_mut(old.node).expect("live omitted child");
            if !can_exit || node.is_window() || !node.is_participating() {
                tree.remove_subtree(old.node, &mut |id| rec.host().remove_window(id));
                continue;
            }
            retained_exits = true;
            // Parents can read child.state().declared even when the layout IDs stay the same.
            if reads_child_state && !old.exiting && node.participates_in_parent_layout() {
                update.dirty |= Dirty::LAYOUT;
            }
            node.mark_exiting();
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
                        let node = tree.node_ref(change.node).expect("updated child");
                        update.include_child(change.changes);
                        if node.participates_in_parent_layout()
                            && ((reads_child_state && old.exiting) || link.data != child.data)
                        {
                            update.dirty |= Dirty::LAYOUT;
                        }
                        if node.is_participating()
                            && !node.is_window()
                            && (link.z_index != child.z_index
                                || (node.is_detached_layer() && old.index != declared.len()))
                        {
                            update.subtree_dirty |= Dirty::RENDER;
                        }
                    }
                    change.node
                }
                None => {
                    let id = tree.mount_node(Some(self.current), view, Vec::new(), rec);
                    if tree.node_ref(id).is_some_and(UiNode::is_detached_layer) {
                        update.subtree_dirty |= Dirty::RENDER;
                    }
                    id
                }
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
        #[cfg(debug_assertions)]
        if let UiKey::Key(id) = key {
            debug_assert!(
                self.explicit_keys.insert(id),
                "explicit key {key:?} is used by more than one sibling"
            );
        }
        self.queued.push(QueuedView {
            key,
            existing: None,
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

    pub(crate) fn declare_provided<V: View>(&mut self, value: ProvidedValue, child: &'a V) {
        self.provided = Some(value);
        self.child(child);
    }
}

impl Tree {
    pub(crate) fn reconcile_with(
        &mut self,
        view: &dyn AnyView,
        env: FrameEnv,
        allow_transitions: bool,
        host: &mut dyn ReconcileHost,
    ) {
        let mut rec = ReconcileCtx::new(host, env, allow_transitions);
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
        let mut node = UiNode::new(
            view.label().map(str::to_owned),
            view.ui_key(),
            parent,
            built.kind,
            rec.allow_transitions(),
            built.body,
        );
        node.set_window(rec.host().window_id());
        self.nodes
            .insert_reserved(id, node)
            .unwrap_or_else(|_| panic!("mounted node must fill its current reservation"));
        id
    }

    pub(super) fn child_candidates(
        &self,
        ids: impl DoubleEndedIterator<Item = NodeId> + ExactSizeIterator,
    ) -> Vec<Candidate> {
        // Matching normally consumes siblings in declaration order. Keep the next
        // candidate at the end so claiming an unchanged child takes constant time.
        ids.enumerate()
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
        let (body, update) = node.take_body().try_update(view, self, id, rec);
        let Some(mut result) = update else {
            return self.replace_node(id, body, view, rec);
        };
        let node = self.node_ref_mut(id).expect("live update node");
        node.redeclare(rec.allow_transitions());
        let owner = rec.host().window_id();
        let moved = node.set_window(owner);
        node.set_identity(view.label(), view.ui_key());
        node.restore_body(body);
        if moved && !node.is_window() {
            self.bind_window_content(id, owner);
        }
        if let Some(ty) = result.changed_provider {
            result.subtree_dirty |= self.invalidate_inherited_from(id, ty, rec.host());
        }
        let node = self.node_ref_mut(id).expect("updated node");
        Reconciled {
            node: id,
            changes: result.finish(node),
        }
    }

    fn replace_node(
        &mut self,
        id: NodeId,
        body: NodeBody,
        view: &dyn AnyView,
        rec: &mut ReconcileCtx<'_>,
    ) -> Reconciled {
        let old = self.node_ref(id).expect("live replacement node");
        let was_exiting = old.is_exiting();
        let was_boundary = old.starts_layout_scope();
        if old.is_window() {
            rec.host().remove_window(id);
        }
        // A replacement takes over child identities and declares its own typed properties.
        let mut old_children = self.child_candidates(body.branch().child_ids());
        // The new parent cannot own the old parent's typed links for retiring children.
        // A replaced retiree itself is never revived by reusing one of its descendants.
        for child in old_children.extract_if(.., |child| was_exiting || child.exiting) {
            self.remove_subtree(child.node, &mut |id| rec.host().remove_window(id));
        }
        let had_old_children = !old_children.is_empty();
        let old_provided = body.branch().provided_value();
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
        let mut invalidate = |ty| {
            let _ = self.invalidate_inherited_from(new_id, ty, rec.host());
        };
        match (old_provided, new_provided) {
            (Some(old), Some(new)) if old.type_id() == new.type_id() => {
                if !old.same_value(&new) {
                    invalidate(new.type_id());
                }
            }
            (Some(old), Some(new)) => {
                invalidate(old.type_id());
                invalidate(new.type_id());
            }
            (Some(old), None) => invalidate(old.type_id()),
            (None, Some(new)) if had_old_children => invalidate(new.type_id()),
            (None, _) => {}
        }
        let replacement = self.node_ref(new_id).expect("mounted replacement");
        let mut changes = ChildChanges::default();
        if replacement.is_participating() && !replacement.is_window() {
            changes.subtree_dirty = Dirty::RENDER;
        }
        // The new ID already changes layout membership for ordinary children.
        if was_boundary || replacement.starts_layout_scope() {
            self.invalidate_caches_from(new_id, Dirty::LAYOUT | Dirty::RENDER);
        }
        Reconciled {
            node: new_id,
            changes,
        }
    }
}
