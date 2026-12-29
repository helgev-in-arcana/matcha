//! Child handles for measurement and placement, and the [`LayoutEffect`] return type.

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::metrics::{Bounds, Constraints, Measured, Position};
use crate::pass::layout::ChildGeometry;
use crate::tree::Tree;
use crate::tree::mount::ChildLink;

use super::{MouseRay, WidgetState};

/// Participating children available to [`super::Widget::measure`]. Child placement is performed
/// by [`super::Widget::layout`].
///
/// ```compile_fail,E0599
/// use matcha_better_tree::{context::Context, metrics::Position, widget::MeasureChildren};
///
/// fn place_during_measure(mut children: MeasureChildren<'_>, ctx: &mut Context<'_>) {
///     children.for_each(|_, mut child| child.layout(Position::default(), ctx));
/// }
/// ```
pub struct MeasureChildren<'a, P = ()> {
    links: &'a [ChildLink<P>],
    tree: &'a mut Tree,
    layout: &'a mut ChildGeometry,
}

impl<'a, P> MeasureChildren<'a, P> {
    pub(crate) fn new(
        links: &'a [ChildLink<P>],
        tree: &'a mut Tree,
        layout: &'a mut ChildGeometry,
    ) -> Self {
        Self {
            links,
            tree,
            layout,
        }
    }

    pub fn len(&self) -> usize {
        self.tree.parent_layout_ids(self.links).count()
    }

    pub fn is_empty(&self) -> bool {
        self.tree.parent_layout_ids(self.links).next().is_none()
    }

    /// Forward the same constraints to every participating child, including
    /// exiting ones. Return the single measurement unchanged, combine multiple
    /// measurements with [`Measured::overlay`], or return the default if empty.
    pub fn measure_passthrough(mut self, constraints: Constraints, ctx: &mut Context) -> Measured {
        let mut measured: Option<Measured> = None;
        self.for_each(|_, mut child| {
            let next = child.measure(constraints, ctx);
            measured = Some(measured.map_or(next, |current| current.overlay(next)));
        });
        measured.unwrap_or_default()
    }

    /// The order is stable across multiple passes within a widget callback. A child handle
    /// can only be used during its visit.
    pub fn for_each(&mut self, mut visit: impl for<'child> FnMut(&'child P, MeasureChild<'child>)) {
        for link in self.links {
            if !self.tree.participates_in_parent_layout(link.node) {
                continue;
            }
            visit(
                &link.data,
                MeasureChild::new(self.tree, link.node, self.layout),
            );
        }
    }
}

/// A child's measurement and query operations for the duration of a visit through
/// [`MeasureChildren::for_each`].
pub struct MeasureChild<'a> {
    tree: &'a mut Tree,
    id: NodeId,
    layout: &'a mut ChildGeometry,
}

impl<'a> MeasureChild<'a> {
    pub(crate) fn new(tree: &'a mut Tree, id: NodeId, layout: &'a mut ChildGeometry) -> Self {
        Self { tree, id, layout }
    }

    /// This child's local state. Participating children are active, including
    /// those exiting their parent (`declared == false`).
    pub fn state(&self) -> WidgetState {
        self.layout.child_state(self.tree, self.id)
    }

    pub fn measure(&mut self, constraints: Constraints, ctx: &mut Context) -> Measured {
        self.layout.measure(self.tree, self.id, constraints, ctx)
    }

    /// Test the child's own shape against a parent-local ray using its last placement.
    /// This calls [`super::WidgetInput::hit_test`] independently of [`super::HitPolicy`]. An exiting
    /// child returns `Some(false)`. A missing placement or unusable transform or ray
    /// yields `None`.
    pub fn hit_test(&mut self, ray: MouseRay, ctx: &mut Context) -> Option<bool> {
        self.layout.hit_test(self.tree, self.id, ray, ctx)
    }
}

/// Participating children in layout order. A retiring child keeps its last declared data;
/// a child awaiting entry is not part of this collection.
pub struct Children<'a, P = ()> {
    inner: MeasureChildren<'a, P>,
}

impl<'a, P> Children<'a, P> {
    pub(crate) fn new(
        links: &'a [ChildLink<P>],
        tree: &'a mut Tree,
        layout: &'a mut ChildGeometry,
    ) -> Self {
        Self {
            inner: MeasureChildren::new(links, tree, layout),
        }
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Borrow the participating children for a shared measurement routine.
    /// The measurements contribute to this layout's cache dependencies.
    /// Once the borrow ends, the same children can be placed with [Self::for_each].
    pub fn as_measure(&mut self) -> &mut MeasureChildren<'a, P> {
        &mut self.inner
    }

    /// Overlay all participating children at the origin with the same bounds,
    /// including any exiting children.
    pub fn layout_passthrough(mut self, bounds: Bounds, ctx: &mut Context) -> LayoutEffect {
        let position = Position {
            bounds,
            ..Position::default()
        };
        self.for_each(|_, mut child| child.layout(position, ctx));
        LayoutEffect::Unchanged
    }

    /// The order is stable across multiple passes within a widget callback. A child handle
    /// can only be used during its visit.
    ///
    /// ```compile_fail,E0521
    /// use matcha_better_tree::widget::{Child, Children};
    ///
    /// fn save_child<'a>(mut children: Children<'a>) -> Option<Child<'a>> {
    ///     let mut saved = None;
    ///     children.for_each(|_, child| saved = Some(child));
    ///     saved
    /// }
    /// ```
    pub fn for_each(&mut self, mut visit: impl for<'child> FnMut(&'child P, Child<'child>)) {
        self.inner
            .for_each(|data, child| visit(data, Child { inner: child }));
    }
}

/// A child's operations for the duration of a visit through [`Children::for_each`].
pub struct Child<'a> {
    inner: MeasureChild<'a>,
}

impl<'a> Child<'a> {
    /// The same local state available during measurement via [`MeasureChild::state`].
    pub fn state(&self) -> WidgetState {
        self.inner.state()
    }

    #[cfg(test)]
    pub(crate) fn new(tree: &'a mut Tree, id: NodeId, layout: &'a mut ChildGeometry) -> Self {
        Self {
            inner: MeasureChild::new(tree, id, layout),
        }
    }

    pub fn measure(&mut self, constraints: Constraints, ctx: &mut Context) -> Measured {
        self.inner.measure(constraints, ctx)
    }

    /// Test the child's own shape against a parent-local ray using its last placement.
    /// This calls [`super::WidgetInput::hit_test`] independently of [`super::HitPolicy`]. An exiting
    /// child returns `Some(false)`. A missing placement or unusable transform or ray
    /// yields `None`.
    pub fn hit_test(&mut self, ray: MouseRay, ctx: &mut Context) -> Option<bool> {
        self.inner.hit_test(ray, ctx)
    }

    /// Place the child using bounds in its own coordinates and an affine mapping to its parent.
    pub fn layout(&mut self, position: Position, ctx: &mut Context) {
        self.inner
            .layout
            .layout(self.inner.tree, self.inner.id, position, ctx);
    }
}

/// Whether this widget's own drawing changed during [layout](super::Widget::layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub enum LayoutEffect {
    /// Keep any cached drawing. Child placement alone does not change the local drawing.
    Unchanged,
    /// Regenerate the local drawing on the next render pass.
    RenderChanged,
}
