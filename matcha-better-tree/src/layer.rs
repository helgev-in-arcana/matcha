//! Declarative window-global layers (`Background` < `Default` < `Overlay`).

use std::marker::PhantomData;

use crate::context::{BuildContext, Context};
use crate::metrics::{Bounds, Constraints, Measured};
use crate::tree::reconcile::DeclContext;
use crate::widget::{
    AnyView, Children, Dirty, Draw, LayoutEffect, MeasureChildren, MouseRay, View, Widget,
};

/// Window-global stacking layer.
///
/// Paint order is strictly [`Background`](Self::Background) < [`Default`](Self::Default)
/// < [`Overlay`](Self::Overlay); hit-testing runs in exact reverse. Within `Background`
/// and `Overlay`, portals follow tree declaration order (pre-order DFS).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Layer {
    Background,
    #[default]
    Default,
    Overlay,
}

/// Non-default layer carried by detached portal nodes so invalid `Default` portal
/// states are unrepresentable on [`NodeKind`](crate::tree::node::NodeKind).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum DetachedLayer {
    Background,
    Overlay,
}

/// Promotes `view` into the window-global [`Layer::Overlay`] layer while keeping it
/// logically mounted under its declaring parent.
///
/// The portal node is excluded from its logical parent's [`MeasureChildren`] and
/// [`Children`], escapes ancestor transforms and clips, and receives its logical parent's
/// composed window-space [`Position`](crate::metrics::Position) through
/// [`Context::anchor`].
pub struct Overlay<V: View> {
    label: Option<String>,
    key: Option<u64>,
    view: V,
}

impl<V: View> Overlay<V> {
    pub fn new(view: V) -> Self {
        Self {
            label: None,
            key: None,
            view,
        }
    }

    /// Borrow the declaration presented in this overlay.
    pub fn view(&self) -> &V {
        &self.view
    }

    /// Edit the declaration used by the next reconciliation.
    pub fn view_mut(&mut self) -> &mut V {
        &mut self.view
    }

    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    pub fn with_key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }
}

impl<V: View> View for Overlay<V> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        LayerPortalWidget::<Self>(PhantomData)
    }
}

/// Promotes `view` into the window-global [`Layer::Background`] layer while keeping it
/// logically mounted under its declaring parent.
///
/// The portal node is excluded from its logical parent's [`MeasureChildren`] and
/// [`Children`], escapes ancestor transforms and clips, and receives its logical parent's
/// composed window-space [`Position`](crate::metrics::Position) through
/// [`Context::anchor`].
pub struct Background<V: View> {
    label: Option<String>,
    key: Option<u64>,
    view: V,
}

impl<V: View> Background<V> {
    pub fn new(view: V) -> Self {
        Self {
            label: None,
            key: None,
            view,
        }
    }

    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    pub fn with_key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }
}

impl<V: View> View for Background<V> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        LayerPortalWidget::<Self>(PhantomData)
    }
}

trait Portal: View<ChildData = ()> {
    fn content(&self) -> (DetachedLayer, &dyn AnyView);
}

impl<V: View> Portal for Overlay<V> {
    fn content(&self) -> (DetachedLayer, &dyn AnyView) {
        (DetachedLayer::Overlay, &self.view)
    }
}

impl<V: View> Portal for Background<V> {
    fn content(&self) -> (DetachedLayer, &dyn AnyView) {
        (DetachedLayer::Background, &self.view)
    }
}

struct LayerPortalWidget<V: View>(PhantomData<fn() -> V>);

impl<V: Portal> Widget for LayerPortalWidget<V> {
    type V = V;

    fn children<'a>(&'a self, view: &'a V, children: &mut DeclContext<'a>) {
        let (layer, child) = view.content();
        children.declare_layer(layer, child);
    }

    fn update(&mut self, _: &Self::V, _: &mut Context<'_>) -> Dirty {
        Dirty::empty()
    }

    fn hit_test(&self, _: Bounds, _: MouseRay, _: &mut Context) -> bool {
        false
    }

    fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
        Measured::default()
    }

    fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutEffect {
        // Portal content is laid out in window space during layout pass 2.
        LayoutEffect::Unchanged
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        Draw::default()
    }
}
