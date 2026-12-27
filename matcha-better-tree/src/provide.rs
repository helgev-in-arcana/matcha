//! Subtree-scoped immutable inherited values with selective dependency invalidation.

use std::any::{Any, TypeId};
use std::marker::PhantomData;
use std::sync::Arc;

use nalgebra::Matrix4;
use smallvec::SmallVec;

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::metrics::{Bounds, Constraints, Measured, Position};
use crate::tree::Tree;
use crate::widget::{
    Children, Dirty, Draw, HitPolicy, LayoutEffect, MeasureChildren, TreeContext, View, Widget,
};

#[cfg(not(web))]
pub(crate) type DynProvided = dyn Any + Send + Sync;
#[cfg(web)]
pub(crate) type DynProvided = dyn Any;

/// Type-erased inherited value retained by a mounted [`Provide`] node.
///
/// Carries the concrete `PartialEq` comparator so reconciliation can detect value
/// equality without downcasting or cloning `T`.
#[derive(Clone)]
pub(crate) struct ProvidedValue {
    ty: TypeId,
    value: Arc<DynProvided>,
    eq: fn(&DynProvided, &DynProvided) -> bool,
}

impl ProvidedValue {
    pub fn new<T: PartialEq + utils::MaybeSendSync + 'static>(value: Arc<T>) -> Self {
        fn eq_typed<T: PartialEq + 'static>(a: &DynProvided, b: &DynProvided) -> bool {
            match (a.downcast_ref::<T>(), b.downcast_ref::<T>()) {
                (Some(a), Some(b)) => a == b,
                _ => false,
            }
        }
        Self {
            ty: TypeId::of::<T>(),
            value,
            eq: eq_typed::<T>,
        }
    }

    pub fn type_id(&self) -> TypeId {
        self.ty
    }

    pub fn same_value(&self, other: &Self) -> bool {
        self.ty == other.ty
            && (Arc::ptr_eq(&self.value, &other.value) || (self.eq)(&*self.value, &*other.value))
    }
}

struct InheritedEntry {
    value: Arc<DynProvided>,
    parent: Option<Arc<InheritedEntry>>,
}

/// Immutable, structurally shared chain of inherited values active for a node's logical subtree.
///
/// Empty scopes are `None` (zero heap allocation); cloning or snapshotting for portals and
/// nested windows is a single `Arc::clone`.
#[derive(Default, Clone)]
pub(crate) struct InheritedScope(Option<Arc<InheritedEntry>>);

impl InheritedScope {
    pub fn empty() -> Self {
        Self(None)
    }

    pub fn push(&self, provided: ProvidedValue) -> Self {
        Self(Some(Arc::new(InheritedEntry {
            value: provided.value,
            parent: self.0.clone(),
        })))
    }

    pub fn push_if_provided(&self, provided: Option<ProvidedValue>) -> Self {
        match provided {
            Some(provided) => self.push(provided),
            None => self.clone(),
        }
    }

    pub fn get<T: utils::MaybeSendSync + 'static>(&self) -> Option<&T> {
        let mut current = self.0.as_deref();
        while let Some(entry) = current {
            if let Some(value) = entry.value.downcast_ref::<T>() {
                return Some(value);
            }
            current = entry.parent.as_deref();
        }
        None
    }

    /// Resolve the inherited scope provided by strict logical ancestors of `id`,
    /// crossing both detached layer portals and nested `Window` boundaries.
    ///
    /// Allocates nothing when no logical ancestor is a [`Provide`] node.
    pub fn resolve_ancestors(tree: &Tree, id: NodeId) -> Self {
        Self::collect_ancestors(tree, id, None)
    }

    pub(crate) fn resolve_in_window(&self, tree: &Tree, id: NodeId) -> Self {
        Self::collect_ancestors(tree, id, Some(self))
    }

    fn collect_ancestors(tree: &Tree, id: NodeId, window_scope: Option<&Self>) -> Self {
        let mut provided = SmallVec::<[ProvidedValue; 8]>::new();
        let mut current = tree.node_ref(id).and_then(|node| node.parent());
        while let Some(ancestor_id) = current {
            let Some(ancestor) = tree.node_ref(ancestor_id) else {
                break;
            };
            if window_scope.is_some() && ancestor.is_window() {
                break;
            }
            if let Some(value) = ancestor.provided_value() {
                provided.push(value);
            }
            current = ancestor.parent();
        }
        let mut scope = window_scope.cloned().unwrap_or_default();
        for value in provided.into_iter().rev() {
            scope = scope.push(value);
        }
        scope
    }
}

/// Supplies an immutable inherited value of type `T` to its logical subtree.
///
/// Descendants read the nearest enclosing value via [`Context::inherited`].
/// Propagation crosses detached layer portals ([`Overlay`](crate::layer::Overlay),
/// [`Background`](crate::layer::Background)) and nested [`Window`](crate::window::Window)
/// boundaries. Nested `Provide<T, _>` nodes shadow outer values of the same type `T`.
///
/// `Provide` is a layout and hit-testing pass-through wrapper around its single child.
/// When updated, equal values (`PartialEq`) preserve all descendant caches without
/// invalidation. Distinct values selectively invalidate only descendant caches that
/// observed `T`, pruning at inner shadowing `Provide<T, _>` nodes.
pub struct Provide<T: PartialEq + utils::MaybeSendSync + 'static, V: View> {
    label: Option<String>,
    key: Option<u64>,
    value: Arc<T>,
    child: V,
}

impl<T: PartialEq + utils::MaybeSendSync + 'static, V: View> Provide<T, V> {
    #[must_use]
    pub fn new(value: T, child: V) -> Self {
        Self::shared(Arc::new(value), child)
    }

    #[must_use]
    pub fn shared(value: Arc<T>, child: V) -> Self {
        Self {
            label: None,
            key: None,
            value,
            child,
        }
    }

    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    #[must_use]
    pub fn with_key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }
}

impl<T: PartialEq + utils::MaybeSendSync + 'static, V: View> View for Provide<T, V> {
    type W = ProvideWidget<T, V>;
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let widget = widget.unwrap_or_else(|| Box::new(ProvideWidget::<T, V>(PhantomData)));
        ctx.children(|children| {
            children.declare_provided(ProvidedValue::new(Arc::clone(&self.value)), &self.child);
        });
        (widget, Dirty::empty())
    }
}

pub struct ProvideWidget<T: PartialEq + utils::MaybeSendSync + 'static, V: View>(
    PhantomData<fn() -> (T, V)>,
);

impl<T: PartialEq + utils::MaybeSendSync + 'static, V: View> Widget for ProvideWidget<T, V> {
    type V = Provide<T, V>;

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::PASSTHROUGH
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_>,
        ctx: &mut Context,
    ) -> Measured {
        let mut measured = Measured::default();
        children.for_each(|_, mut child| {
            measured = child.measure(constraints, ctx);
        });
        measured
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_>,
        ctx: &mut Context,
    ) -> LayoutEffect {
        let position = Position {
            bounds,
            affine: Matrix4::identity(),
        };
        children.for_each(|_, mut child| {
            child.layout(position, ctx);
        });
        LayoutEffect::Unchanged
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        Draw::default()
    }
}
