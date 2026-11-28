//! Declarative native windows hosted in the application's UI tree.

use std::marker::PhantomData;
use std::sync::Arc;

use crate::context::{BuildContext, Context};
use crate::metrics::{Bounds, Constraints, Measured};
use crate::tree::reconcile::DeclContext;
use crate::widget::{
    Children, Draw, LayoutResult, MeasureChildren, MouseRay, UpdateResult, View, Widget,
};

pub mod config;
use config::{WindowConfig, WindowSpec};

/// Declares an independent native window, with content in the same UI tree.
pub struct Window<V: View> {
    label: Option<String>,
    key: Option<u64>,
    spec: WindowSpec,
    view: V,
}

impl<V: View> Window<V> {
    pub fn new(view: V) -> Self {
        Self {
            label: None,
            key: None,
            spec: WindowSpec::default(),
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

    pub fn with_config(mut self, config: WindowConfig) -> Self {
        self.spec.config = config;
        self
    }

    /// Notify the model when the user asks to close this window. The native
    /// window stays open until the model omits its declaration.
    pub fn on_close_requested(
        mut self,
        callback: impl Fn() + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.spec.on_close_requested = Some(Arc::new(callback));
        self
    }
}

impl<V: View> View for Window<V> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        WindowWidget::<V>(PhantomData)
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a>) {
        children.declare_window(&self.spec, &self.view);
    }
}

struct WindowWidget<V: View>(PhantomData<fn() -> V>);

impl<V: View> Widget for WindowWidget<V> {
    type V = Window<V>;

    fn update(&mut self, _: &Self::V, _: &mut Context<'_>) -> UpdateResult {
        UpdateResult::empty()
    }

    fn hit_test(&self, _: Bounds, _: MouseRay, _: &mut Context) -> bool {
        false
    }

    fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
        Measured::default()
    }

    fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutResult {
        // Window content is laid out independently of this zero-size declaration.
        LayoutResult::Unchanged
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        Draw::default()
    }
}
