//! Declarative window-global layers (`Background` < `Default` < `Overlay`).

mod camera;
pub(crate) use camera::{CameraSettings, Cameras, WindowCamera};
pub use render_interface::{Camera, DepthRange, Projection};
use std::marker::PhantomData;

use crate::context::Context;
use crate::metrics::{Bounds, Constraints, Measured};
use crate::widget::{
    Children, Dirty, LayoutEffect, MeasureChildren, MouseRay, TreeContext, View, Widget,
    WidgetInput, WidgetRender,
};

/// Depth at the start of a window-global layer. Color is always preserved.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum DepthLoad {
    /// Keep the preceding layer's depth and compare hits across the boundary.
    Load,
    /// Begin an independent depth comparison, retaining earlier layers on a miss.
    #[default]
    Clear,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DepthSettings {
    pub test: bool,
    pub range: DepthRange,
    pub hit_range: Option<DepthRange>,
    default_layer: DepthLoad,
    overlay: DepthLoad,
}

impl Default for DepthSettings {
    fn default() -> Self {
        Self {
            test: false,
            range: DepthRange::new(-10000.0, 10000.0),
            hit_range: None,
            default_layer: DepthLoad::Clear,
            overlay: DepthLoad::Clear,
        }
    }
}

impl DepthSettings {
    pub fn set_load(&mut self, layer: Layer, load: DepthLoad) {
        match layer {
            Layer::Background => {} // There is no preceding layer.
            Layer::Default => self.default_layer = load,
            Layer::Overlay => self.overlay = load,
        }
    }

    pub fn load(self, layer: Layer) -> DepthLoad {
        match layer {
            Layer::Background => DepthLoad::Clear,
            Layer::Default => self.default_layer,
            Layer::Overlay => self.overlay,
        }
    }

    pub fn input_range(self) -> DepthRange {
        self.hit_range.unwrap_or(self.range)
    }

    pub fn ray(self, ray: MouseRay) -> MouseRay {
        // Keep t in the original logical units. Normalizing it to [0, 1]
        // introduces avoidable rounding when reconstructing local intersections.
        let range = self.input_range();
        MouseRay {
            origin: ray.point_at(range.near()),
            min_t: 0.0,
            max_t: range.far() - range.near(),
            ..ray
        }
    }
}

/// Window-global stacking layer.
///
/// Paint order is strictly [`Background`](Self::Background) < [`Default`](Self::Default)
/// < [`Overlay`](Self::Overlay); hit-testing visits in reverse, comparing depth within shared layers.
/// Within `Background` and `Overlay`, portals follow tree declaration order (pre-order DFS).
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

impl From<DetachedLayer> for Layer {
    fn from(layer: DetachedLayer) -> Self {
        match layer {
            DetachedLayer::Background => Self::Background,
            DetachedLayer::Overlay => Self::Overlay,
        }
    }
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
    type W = LayerPortalWidget<Self>;
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let widget = widget.unwrap_or_else(|| Box::new(LayerPortalWidget::<Self>(PhantomData)));
        ctx.layer(DetachedLayer::Overlay, &self.view);
        (widget, Dirty::empty())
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
    type W = LayerPortalWidget<Self>;
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let widget = widget.unwrap_or_else(|| Box::new(LayerPortalWidget::<Self>(PhantomData)));
        ctx.layer(DetachedLayer::Background, &self.view);
        (widget, Dirty::empty())
    }
}

pub struct LayerPortalWidget<V: View>(PhantomData<fn() -> V>);

impl<V: View<W = Self, ChildData = ()>> Widget for LayerPortalWidget<V> {
    type V = V;

    fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
        Measured::default()
    }

    fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutEffect {
        // Portal content is laid out in window space during layout pass 2.
        LayoutEffect::Unchanged
    }
}

impl<V: View<W = Self, ChildData = ()>> WidgetInput for LayerPortalWidget<V> {
    fn hit_test(&self, _: Bounds, _: MouseRay, _: &mut Context) -> Option<f32> {
        None
    }
}

impl<V: View<W = Self, ChildData = ()>> WidgetRender for LayerPortalWidget<V> {}
