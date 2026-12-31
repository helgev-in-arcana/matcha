//! Declarative native windows hosted in the application's UI tree.

use std::sync::Arc;

use render_interface::DepthRange;

use crate::context::Context;
use crate::layer::{DepthLoad, Layer, WindowCamera};
use crate::metrics::{Bounds, Constraints, Measured};
use crate::shared::Shared;
use crate::widget::{
    Children, Dirty, LayoutEffect, MeasureChildren, MouseRay, PollEffect, TreeContext, View,
    Widget, WidgetInput, WidgetRender, WidgetState,
};

pub mod config;
use config::{WindowConfig, WindowSpec};

#[cfg(not(web))]
type MakeView<V> = dyn Fn() -> V + Send + Sync;
#[cfg(web)]
type MakeView<V> = dyn Fn() -> V;

enum WindowContent<V> {
    View(Shared<V>),
    Make(Shared<MakeView<V>>),
}

impl<V> Clone for WindowContent<V> {
    fn clone(&self) -> Self {
        match self {
            Self::View(view) => Self::View(Shared::clone(view)),
            Self::Make(make) => Self::Make(Shared::clone(make)),
        }
    }
}

/// Declares an independent native window, with content in the same UI tree.
pub struct Window<V: View> {
    label: Option<String>,
    key: Option<u64>,
    spec: WindowSpec,
    content: WindowContent<V>,
}

impl<V: View> Window<V> {
    /// Hold a reusable declaration until the window is ready for a frame.
    pub fn new(view: V) -> Self {
        Self::from_content(WindowContent::View(Shared::new(view)))
    }

    /// Produce the latest declaration on this window's next redraw.
    pub fn new_with(make: impl Fn() -> V + utils::MaybeSendSync + 'static) -> Self {
        Self::from_content(WindowContent::Make(Shared::new(make)))
    }

    fn from_content(content: WindowContent<V>) -> Self {
        Self {
            label: None,
            key: None,
            spec: WindowSpec::default(),
            content,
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

    /// Override the app's rendering settings for this window. Omitting this
    /// on the next declaration restores the app defaults. Unsupported sample
    /// counts fall back to 1x while preserving the requested depth test.
    pub fn with_renderer_config(mut self, config: plain_renderer::PlainRendererConfig) -> Self {
        self.spec.renderer = Some(config);
        self
    }

    /// Common camera for the window and all layers without an override.
    /// Perspective requires a strictly positive depth range.
    pub fn with_camera(mut self, camera: render_interface::Camera) -> Self {
        self.spec
            .cameras
            .get_or_insert_with(Default::default)
            .default = WindowCamera::Fixed(camera);
        self
    }

    /// Build the common camera from the frame's logical viewport size.
    /// The same snapshot is used for rendering and picking, including after
    /// resize and DPI changes. Perspective requires a positive depth range.
    pub fn with_camera_for_viewport(
        mut self,
        make: impl Fn([f32; 2]) -> render_interface::Camera + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.spec
            .cameras
            .get_or_insert_with(Default::default)
            .default = WindowCamera::ForViewport(Shared::new(make));
        self
    }

    /// Override a layer's camera and its camera-space clipping interval.
    /// Default sets the common camera. Different adjacent cameras or ranges
    /// require DepthLoad::Clear. Invalid combinations panic at frame setup.
    pub fn with_layer_camera(
        mut self,
        layer: Layer,
        camera: render_interface::Camera,
        range: DepthRange,
    ) -> Self {
        let cameras = self.spec.cameras.get_or_insert_with(Default::default);
        match layer {
            Layer::Default => {
                cameras.default = WindowCamera::Fixed(camera);
                self.spec.depth.range = range;
            }
            Layer::Background => cameras.background = Some((camera, range)),
            Layer::Overlay => cameras.overlay = Some((camera, range)),
        }
        self
    }

    /// Request a camera-space scene range and use it for input unless overridden.
    /// Defaults to -10000..=10000 logical pixels. Requires finite near < far
    /// and finite extent. PlainRenderer clips even with depth testing off.
    pub fn with_depth_range(mut self, near: f32, far: f32) -> Self {
        self.spec.depth.range = DepthRange::new(near, far);
        self
    }

    /// Override the pointer interval independently of rendering, in either
    /// depth mode. Requires finite near < far and finite extent.
    pub fn with_hit_test_depth_range(mut self, near: f32, far: f32) -> Self {
        self.spec.depth.hit_range = Some(DepthRange::new(near, far));
        self
    }

    /// Select whether this layer inherits depth. Defaults to clear. Background
    /// always starts clear.
    pub fn with_layer_depth(mut self, layer: Layer, load: DepthLoad) -> Self {
        self.spec.depth.set_load(layer, load);
        self
    }

    /// Thickness available to the root layout and detached layers, in logical pixels.
    /// Defaults to zero. Does not move the root or enable renderer depth testing.
    pub fn with_layout_depth(mut self, depth: f32) -> Self {
        assert!(depth.is_finite() && depth >= 0.0, "invalid layout depth");
        self.spec.layout_depth = depth;
        self
    }

    pub fn with_config(mut self, config: WindowConfig) -> Self {
        self.spec.config = config;
        self
    }

    /// Notify the caller when the user asks to close this window. The native
    /// window stays open until its parent omits this declaration.
    pub fn on_close_requested(
        mut self,
        callback: impl Fn() + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.spec.on_close_requested = Some(Arc::new(callback));
        self
    }
}

impl<V: View> View for Window<V> {
    type W = WindowWidget<V>;
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let mut widget = widget.unwrap_or_else(|| Box::new(WindowWidget { pending: None }));
        widget.pending = Some(self.content.clone());
        ctx.window(&self.spec);
        (widget, Dirty::empty())
    }
}

pub struct WindowWidget<V: View> {
    pending: Option<WindowContent<V>>,
}

impl<V: View> Widget for WindowWidget<V> {
    type V = Window<V>;

    fn poll(&mut self, state: WidgetState, ctx: TreeContext<'_>) -> PollEffect {
        if let Some(content) = self.pending.take() {
            match content {
                WindowContent::View(view) => ctx.children(|c| c.child(&*view)),
                WindowContent::Make(make) => {
                    let view = make();
                    ctx.children(|c| c.child(&view));
                }
            }
        }
        state.default_effect()
    }

    fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
        Measured::default()
    }

    fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutEffect {
        // Window content is laid out independently of this zero-size declaration.
        LayoutEffect::Unchanged
    }
}

impl<V: View> WidgetInput for WindowWidget<V> {
    fn hit_test(&self, _: Bounds, _: MouseRay, _: &mut Context) -> Option<f32> {
        None
    }
}

impl<V: View> WidgetRender for WindowWidget<V> {}
